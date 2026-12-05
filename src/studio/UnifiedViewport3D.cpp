#include "UnifiedViewport3D.h"
#include "z2c/cad/CADHierarchyBuilder.h"

#include <QKeyEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QSurfaceFormat>
#include <QWheelEvent>
#include <QtMath>
#include <algorithm>
#include <cmath>
#include <queue>

namespace z2c {

UnifiedViewport3D::UnifiedViewport3D(QWidget* parent)
    : QOpenGLWidget(parent) {
    setFocusPolicy(Qt::StrongFocus);
    setMouseTracking(true);
    QSurfaceFormat fmt;
    fmt.setDepthBufferSize(24);
    fmt.setSamples(4);
    setFormat(fmt);
    _rubber_band = new QRubberBand(QRubberBand::Rectangle, this);
}

UnifiedViewport3D::~UnifiedViewport3D() {
    makeCurrent();
    if (_vbo_cloud_xyz) glDeleteBuffers(1, &_vbo_cloud_xyz);
    if (_vbo_cloud_rgb) glDeleteBuffers(1, &_vbo_cloud_rgb);
    if (_vbo_mesh_xyz) glDeleteBuffers(1, &_vbo_mesh_xyz);
    if (_vbo_mesh_nrm) glDeleteBuffers(1, &_vbo_mesh_nrm);
    if (_vbo_mesh_rgb) glDeleteBuffers(1, &_vbo_mesh_rgb);
    if (_ebo_mesh) glDeleteBuffers(1, &_ebo_mesh);
    doneCurrent();
}

void UnifiedViewport3D::initializeGL() {
    initializeOpenGLFunctions();
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glGenBuffers(1, &_vbo_cloud_xyz);
    glGenBuffers(1, &_vbo_cloud_rgb);
    glGenBuffers(1, &_vbo_mesh_xyz);
    glGenBuffers(1, &_vbo_mesh_nrm);
    glGenBuffers(1, &_vbo_mesh_rgb);
    glGenBuffers(1, &_ebo_mesh);
}

void UnifiedViewport3D::resizeGL(int w, int h) {
    glViewport(0, 0, w, h);
}

void UnifiedViewport3D::setDisplayMode(DisplayMode mode) {
    _mode = mode;
    update();
}

void UnifiedViewport3D::updatePointCloudFromRgbd(const RgbdFrame& frame, int stride) {
    if (!frame.valid()) return;
    const int step = std::max(1, stride);
    const auto& intr = frame.intrinsics;
    const int W = frame.depth_z16.cols;
    const int H = frame.depth_z16.rows;
    const bool has_rgb = (!frame.rgb.empty() && frame.rgb.cols == W && frame.rgb.rows == H);

    _cloud_xyz.clear();
    _cloud_rgb.clear();
    const size_t cap = static_cast<size_t>((W / step + 1) * (H / step + 1));
    _cloud_xyz.reserve(cap * 3);
    _cloud_rgb.reserve(cap * 3);

    for (int y = 0; y < H; y += step) {
        const auto* dr = frame.depth_z16.ptr<uint16_t>(y);
        const auto* cr = has_rgb ? frame.rgb.ptr<cv::Vec3b>(y) : nullptr;
        for (int x = 0; x < W; x += step) {
            if (dr[x] == 0) continue;
            const double zm = intr.compensateDepthM(dr[x] * intr.depth_scale);
            if (zm < 0.10 || zm > 2.80) continue;
            const float px = static_cast<float>((x - intr.principalX()) * zm / intr.fx);
            const float py = static_cast<float>(-(y - intr.principalY()) * zm / intr.fy);
            const float pz = static_cast<float>(-zm);
            _cloud_xyz.push_back(px);
            _cloud_xyz.push_back(py);
            _cloud_xyz.push_back(pz);
            if (cr) {
                _cloud_rgb.push_back(cr[x][2]);
                _cloud_rgb.push_back(cr[x][1]);
                _cloud_rgb.push_back(cr[x][0]);
            } else {
                _cloud_rgb.push_back(140);
                _cloud_rgb.push_back(190);
                _cloud_rgb.push_back(240);
            }
        }
    }
    _cloud_count = static_cast<int>(_cloud_xyz.size() / 3);
    _cloud_dirty = true;
    if (_mode == DisplayMode::LivePointCloud) update();
}

void UnifiedViewport3D::setCanonicalMesh(const CanonicalMesh& mesh, bool reset_history, bool auto_center) {
    const size_t nv = mesh.vertices.size();
    _vx.resize(nv); _vy.resize(nv); _vz.resize(nv);
    _vnx.resize(nv); _vny.resize(nv); _vnz.resize(nv);
    _vr.resize(nv); _vg.resize(nv); _vb.resize(nv);

    for (size_t i = 0; i < nv; ++i) {
        _vx[i] = static_cast<float>(mesh.vertices[i][0]);
        _vy[i] = static_cast<float>(mesh.vertices[i][1]);
        _vz[i] = static_cast<float>(mesh.vertices[i][2]);
        const cv::Vec3d n = (i < mesh.vertex_normals.size()) ? mesh.vertex_normals[i] : cv::Vec3d(0, 0, 1);
        _vnx[i] = static_cast<float>(n[0]);
        _vny[i] = static_cast<float>(n[1]);
        _vnz[i] = static_cast<float>(n[2]);
        const cv::Vec3b c = (i < mesh.vertex_colors.size()) ? mesh.vertex_colors[i] : cv::Vec3b(165, 185, 210);
        _vr[i] = c[0]; _vg[i] = c[1]; _vb[i] = c[2];
    }
    _orig_vr = _vr; _orig_vg = _vg; _orig_vb = _vb;
    _region_colored = false;

    _faces.clear();
    _faces.reserve(mesh.triangles.size() * 3);
    for (const auto& t : mesh.triangles) {
        _faces.push_back(static_cast<uint32_t>(t[0]));
        _faces.push_back(static_cast<uint32_t>(t[1]));
        _faces.push_back(static_cast<uint32_t>(t[2]));
    }
    if (reset_history) _history.clear();
    _mesh_dirty = true;
    if (auto_center) autoCenter();
    emit meshChanged(triangleCount());
    update();
}

void UnifiedViewport3D::clearMesh() {
    _vx.clear(); _vy.clear(); _vz.clear();
    _vnx.clear(); _vny.clear(); _vnz.clear();
    _vr.clear(); _vg.clear(); _vb.clear();
    _orig_vr.clear(); _orig_vg.clear(); _orig_vb.clear();
    _faces.clear();
    _history.clear();
    _region_colored = false;
    _mesh_dirty = false;
    clearPoseInspectionOverlay();
    update();
}

CanonicalMesh UnifiedViewport3D::exportCanonicalMesh() const {
    CanonicalMesh m;
    const size_t nv = _vx.size();
    m.vertices.resize(nv);
    m.vertex_colors.resize(nv);
    const auto& r_src = (_region_colored && _orig_vr.size() == nv) ? _orig_vr : _vr;
    const auto& g_src = (_region_colored && _orig_vg.size() == nv) ? _orig_vg : _vg;
    const auto& b_src = (_region_colored && _orig_vb.size() == nv) ? _orig_vb : _vb;
    for (size_t i = 0; i < nv; ++i) {
        m.vertices[i] = cv::Vec3d(_vx[i], _vy[i], _vz[i]);
        m.vertex_colors[i] = cv::Vec3b(r_src[i], g_src[i], b_src[i]);
    }
    m.triangles.reserve(_faces.size() / 3);
    for (size_t t = 0; t + 2 < _faces.size(); t += 3) {
        m.triangles.emplace_back(static_cast<int>(_faces[t]),
                                 static_cast<int>(_faces[t + 1]),
                                 static_cast<int>(_faces[t + 2]));
    }
    m.updateBounds();
    m.computeNormals();
    return m;
}

bool UnifiedViewport3D::loadMeshFile(const QString& path) {
    CanonicalMesh m;
    if (!m.loadFromFile(path.toStdString())) {
        emit statusMessage("Không thể đọc file Mesh: " + path);
        return false;
    }
    // Auto-normalize mm -> meters & center at Area-Weighted Centroid for consistent 3D camera scale
    m.normalizeToCanonicalMetric(true);
    setCanonicalMesh(m, true, true);
    setDisplayMode(DisplayMode::Mesh3D);
    emit statusMessage(QString("Đã nạp %1 (%2 tam giác, đường chéo %3 mm)")
                           .arg(path).arg(triangleCount()).arg(m.bounding_diag_m * 1000.0, 0, 'f', 1));
    return true;
}

bool UnifiedViewport3D::savePlyFile(const QString& path) const {
    return exportCanonicalMesh().saveBinaryPly(path.toStdString());
}

bool UnifiedViewport3D::saveObjFile(const QString& path) const {
    return exportCanonicalMesh().saveObj(path.toStdString());
}

bool UnifiedViewport3D::saveScreenshotPng(const QString& path) {
    QImage img = grabFramebuffer();
    if (img.isNull()) return false;
    return img.save(path, "PNG");
}

void UnifiedViewport3D::applyEulerRotationDeg(double roll_deg, double pitch_deg, double yaw_deg) {
    if (_faces.empty()) return;
    CanonicalMesh m = exportCanonicalMesh();
    m.applyEulerRotationDeg(roll_deg, pitch_deg, yaw_deg, true);
    setCanonicalMesh(m, true, true);
    emit statusMessage(QString("Đã xoay gốc tọa độ CAD (%1°, %2°, %3°).")
                           .arg(roll_deg, 0, 'f', 1).arg(pitch_deg, 0, 'f', 1).arg(yaw_deg, 0, 'f', 1));
}

int UnifiedViewport3D::setDihedralRegionColoring(bool enable) {
    if (_faces.empty()) return 0;
    if (!enable) {
        if (_orig_vr.size() == _vx.size()) {
            _vr = _orig_vr; _vg = _orig_vg; _vb = _orig_vb;
            _region_colored = false;
            _mesh_dirty = true;
            update();
        }
        return 0;
    }

    CanonicalMesh m = exportCanonicalMesh();
    const auto res = CADHierarchyBuilder::build(m, 15.0, 16);
    if (!res.valid || res.region_ids.empty()) return 0;

    // Duplicate vertices per triangle only if needed? Fast vertex coloring via golden-ratio hue
    auto regionColor = [](int rid) -> cv::Vec3b {
        const double hue = std::fmod(std::abs(rid) * 0.61803398875, 1.0) * 6.0;
        const double f = hue - std::floor(hue);
        const double p = 0.22, q = 0.92 * (1.0 - 0.75 * f), t = 0.92 * (1.0 - 0.75 * (1.0 - f));
        const int hi = static_cast<int>(hue) % 6;
        double r = 0.9, g = 0.9, b = 0.9;
        if (hi == 0) { r = 0.92; g = t; b = p; }
        else if (hi == 1) { r = q; g = 0.92; b = p; }
        else if (hi == 2) { r = p; g = 0.92; b = t; }
        else if (hi == 3) { r = p; g = q; b = 0.92; }
        else if (hi == 4) { r = t; g = p; b = 0.92; }
        else { r = 0.92; g = p; b = q; }
        return cv::Vec3b(static_cast<uint8_t>(r * 255), static_cast<uint8_t>(g * 255), static_cast<uint8_t>(b * 255));
    };

    const size_t nt = std::min(m.triangles.size(), res.region_ids.size());
    for (size_t ti = 0; ti < nt; ++ti) {
        const cv::Vec3b col = regionColor(res.region_ids[ti]);
        const auto& tri = m.triangles[ti];
        for (int k = 0; k < 3; ++k) {
            const int vi = tri[k];
            if (vi >= 0 && static_cast<size_t>(vi) < _vr.size()) {
                _vr[vi] = col[0]; _vg[vi] = col[1]; _vb[vi] = col[2];
            }
        }
    }
    _region_colored = true;
    _mesh_dirty = true;
    update();
    return res.summary.num_regions;
}

void UnifiedViewport3D::setPoseInspectionOverlay(const std::vector<ObjectPose>& poses,
                                                 const CameraIntrinsics& intr,
                                                 const std::vector<cv::Vec3f>& fallback_cad_pts) {
    _fov_lines.clear();
    _aligned_pts.clear();
    _aligned_cols.clear();
    _fallback_surf_pts = fallback_cad_pts;

    if (poses.empty() || !poses.front().valid) {
        update();
        return;
    }

    // 1. Estimated Camera FOV Frustum in CAD space (from primary instance)
    {
        const auto& p = poses.front();
        const cv::Matx33d Rt = p.R.t();
        const cv::Vec3d cam_o = -(Rt * p.t);
        const double fw = (intr.width > 0) ? intr.width : 640.0;
        const double fh = (intr.height > 0) ? intr.height : 480.0;
        const double fx = (intr.fx > 50.0) ? intr.fx : 600.0;
        const double fy = (intr.fy > 50.0) ? intr.fy : 600.0;
        const double cx = intr.principalX();
        const double cy = intr.principalY();
        const double zf = std::clamp(cv::norm(p.t) * 0.45, 0.14, 0.55);

        auto toCad = [&](const cv::Vec3d& pc) -> cv::Vec3f {
            const cv::Vec3d pw = Rt * (pc - p.t);
            return cv::Vec3f(static_cast<float>(pw[0]), static_cast<float>(pw[1]), static_cast<float>(pw[2]));
        };
        const cv::Vec3f o(static_cast<float>(cam_o[0]), static_cast<float>(cam_o[1]), static_cast<float>(cam_o[2]));
        const cv::Vec3f tl = toCad(cv::Vec3d((0 - cx) * zf / fx, (0 - cy) * zf / fy, zf));
        const cv::Vec3f tr = toCad(cv::Vec3d((fw - cx) * zf / fx, (0 - cy) * zf / fy, zf));
        const cv::Vec3f br = toCad(cv::Vec3d((fw - cx) * zf / fx, (fh - cy) * zf / fy, zf));
        const cv::Vec3f bl = toCad(cv::Vec3d((0 - cx) * zf / fx, (fh - cy) * zf / fy, zf));

        _fov_lines = {o, tl, o, tr, o, br, o, bl, tl, tr, tr, br, br, bl, bl, tl};
    }

    // 2. Transform segmented foreground cluster points into CAD space
    static const cv::Vec3b kCols[4] = {{0, 255, 210}, {255, 155, 30}, {235, 90, 250}, {255, 235, 30}};
    for (size_t i = 0; i < poses.size(); ++i) {
        const auto& pi = poses[i];
        if (!pi.valid || pi.segmented_points.empty()) continue;
        const cv::Matx33d Rt = pi.R.t();
        const cv::Vec3b col = kCols[i % 4];
        const size_t step = std::max<size_t>(1, pi.segmented_points.size() / 900);
        for (size_t k = 0; k < pi.segmented_points.size(); k += step) {
            const cv::Vec3d pc(pi.segmented_points[k]);
            const cv::Vec3d pw = Rt * (pc - pi.t);
            _aligned_pts.emplace_back(static_cast<float>(pw[0]), static_cast<float>(pw[1]), static_cast<float>(pw[2]));
            _aligned_cols.push_back(col);
        }
    }
    setDisplayMode(DisplayMode::Mesh3D);
    update();
}

void UnifiedViewport3D::clearPoseInspectionOverlay() {
    _fov_lines.clear();
    _aligned_pts.clear();
    _aligned_cols.clear();
    _fallback_surf_pts.clear();
    update();
}

void UnifiedViewport3D::uploadCloudBuffers() {
    if (_cloud_count <= 0) return;
    glBindBuffer(GL_ARRAY_BUFFER, _vbo_cloud_xyz);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(_cloud_xyz.size() * sizeof(float)),
                 _cloud_xyz.data(), GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, _vbo_cloud_rgb);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(_cloud_rgb.size() * sizeof(uint8_t)),
                 _cloud_rgb.data(), GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

void UnifiedViewport3D::uploadMeshBuffers() {
    const size_t n = _vx.size();
    if (n == 0) return;
    std::vector<float> xyz(n * 3), nrm(n * 3);
    std::vector<uint8_t> rgb(n * 3);
    for (size_t i = 0; i < n; ++i) {
        xyz[i * 3 + 0] = _vx[i]; xyz[i * 3 + 1] = _vy[i]; xyz[i * 3 + 2] = _vz[i];
        nrm[i * 3 + 0] = _vnx[i]; nrm[i * 3 + 1] = _vny[i]; nrm[i * 3 + 2] = _vnz[i];
        rgb[i * 3 + 0] = _vr[i]; rgb[i * 3 + 1] = _vg[i]; rgb[i * 3 + 2] = _vb[i];
    }
    glBindBuffer(GL_ARRAY_BUFFER, _vbo_mesh_xyz);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(xyz.size() * sizeof(float)), xyz.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, _vbo_mesh_nrm);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(nrm.size() * sizeof(float)), nrm.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, _vbo_mesh_rgb);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(rgb.size() * sizeof(uint8_t)), rgb.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, _ebo_mesh);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(_faces.size() * sizeof(uint32_t)),
                 _faces.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
}

void UnifiedViewport3D::drawGrid(float scale) {
    glDisable(GL_LIGHTING);
    glColor3f(_white_bg ? 0.80f : 0.20f, _white_bg ? 0.82f : 0.24f, _white_bg ? 0.85f : 0.30f);
    glBegin(GL_LINES);
    const int N = 10;
    const float step = scale / N;
    for (int i = -N; i <= N; ++i) {
        const float p = i * step;
        glVertex3f(p, -scale * 0.4f, -scale); glVertex3f(p, -scale * 0.4f, scale);
        glVertex3f(-scale, -scale * 0.4f, p); glVertex3f(scale, -scale * 0.4f, p);
    }
    glEnd();
}

void UnifiedViewport3D::drawOriginAxes(float len) {
    if (!_show_axes) return;
    glDisable(GL_LIGHTING);
    glLineWidth(2.2f);
    glBegin(GL_LINES);
    glColor3f(0.95f, 0.25f, 0.25f); glVertex3f(0, 0, 0); glVertex3f(len, 0, 0);
    glColor3f(0.25f, 0.90f, 0.35f); glVertex3f(0, 0, 0); glVertex3f(0, len, 0);
    glColor3f(0.25f, 0.65f, 1.00f); glVertex3f(0, 0, 0); glVertex3f(0, 0, len);
    glEnd();
    glLineWidth(1.0f);
}

void UnifiedViewport3D::paintGL() {
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    if (_white_bg) glClearColor(0.96f, 0.97f, 0.98f, 1.0f);
    else glClearColor(0.06f, 0.08f, 0.12f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    const QMatrix4x4 proj = projMatrix();
    const QMatrix4x4 view = viewMatrix();
    glMatrixMode(GL_PROJECTION);
    glLoadMatrixf(proj.constData());
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    GLfloat light_pos[] = {0.0f, 0.0f, 1.0f, 0.0f};
    GLfloat amb[] = {0.58f, 0.58f, 0.60f, 1.0f};
    GLfloat dif[] = {0.55f, 0.55f, 0.55f, 1.0f};
    glLightfv(GL_LIGHT0, GL_POSITION, light_pos);
    glLightfv(GL_LIGHT0, GL_AMBIENT, amb);
    glLightfv(GL_LIGHT0, GL_DIFFUSE, dif);

    glLoadMatrixf(view.constData());
    drawGrid(std::max(0.20f, _distance * 0.55f));
    drawOriginAxes(std::clamp(_distance * 0.14f, 0.03f, 0.20f));

    if (_mode == DisplayMode::LivePointCloud) {
        if (_cloud_dirty) {
            uploadCloudBuffers();
            _cloud_dirty = false;
        }
        if (_cloud_count > 0) {
            glDisable(GL_LIGHTING);
            glPointSize(2.5f);
            glEnableClientState(GL_VERTEX_ARRAY);
            glEnableClientState(GL_COLOR_ARRAY);
            glBindBuffer(GL_ARRAY_BUFFER, _vbo_cloud_xyz);
            glVertexPointer(3, GL_FLOAT, 0, nullptr);
            glBindBuffer(GL_ARRAY_BUFFER, _vbo_cloud_rgb);
            glColorPointer(3, GL_UNSIGNED_BYTE, 0, nullptr);
            glDrawArrays(GL_POINTS, 0, _cloud_count);
            glDisableClientState(GL_VERTEX_ARRAY);
            glDisableClientState(GL_COLOR_ARRAY);
            glBindBuffer(GL_ARRAY_BUFFER, 0);
        }
    } else {
        if (_mesh_dirty) {
            uploadMeshBuffers();
            _mesh_dirty = false;
        }
        if (!_faces.empty()) {
            glEnable(GL_LIGHTING);
            glEnable(GL_LIGHT0);
            glEnable(GL_COLOR_MATERIAL);
            glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);
            glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE);
            glEnable(GL_NORMALIZE);

            glPolygonMode(GL_FRONT_AND_BACK, _wireframe ? GL_LINE : GL_FILL);
            glEnableClientState(GL_VERTEX_ARRAY);
            glEnableClientState(GL_NORMAL_ARRAY);
            glEnableClientState(GL_COLOR_ARRAY);
            glBindBuffer(GL_ARRAY_BUFFER, _vbo_mesh_xyz);
            glVertexPointer(3, GL_FLOAT, 0, nullptr);
            glBindBuffer(GL_ARRAY_BUFFER, _vbo_mesh_nrm);
            glNormalPointer(GL_FLOAT, 0, nullptr);
            glBindBuffer(GL_ARRAY_BUFFER, _vbo_mesh_rgb);
            glColorPointer(3, GL_UNSIGNED_BYTE, 0, nullptr);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, _ebo_mesh);
            glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(_faces.size()), GL_UNSIGNED_INT, nullptr);
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);

            glDisableClientState(GL_VERTEX_ARRAY);
            glDisableClientState(GL_NORMAL_ARRAY);
            glDisableClientState(GL_COLOR_ARRAY);
            glBindBuffer(GL_ARRAY_BUFFER, 0);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
        } else if (!_fallback_surf_pts.empty()) {
            // Render embedded Black-Box ONNX surface cloud when no .stl/.ply is loaded
            glDisable(GL_LIGHTING);
            glPointSize(2.2f);
            glColor3f(0.58f, 0.72f, 0.88f);
            glBegin(GL_POINTS);
            const size_t step = std::max<size_t>(1, _fallback_surf_pts.size() / 4000);
            for (size_t i = 0; i < _fallback_surf_pts.size(); i += step) {
                glVertex3f(_fallback_surf_pts[i][0], _fallback_surf_pts[i][1], _fallback_surf_pts[i][2]);
            }
            glEnd();
        }

        // Draw 3D Pose Inspection Overlays (Camera FOV + Aligned Scene Points)
        if (!_fov_lines.empty()) {
            glDisable(GL_LIGHTING);
            glLineWidth(2.0f);
            glColor3f(0.0f, 0.95f, 0.45f);
            glBegin(GL_LINES);
            for (const auto& v : _fov_lines) glVertex3f(v[0], v[1], v[2]);
            glEnd();
            glLineWidth(1.0f);
        }
        if (!_aligned_pts.empty()) {
            glDisable(GL_LIGHTING);
            glPointSize(3.6f);
            glBegin(GL_POINTS);
            for (size_t i = 0; i < _aligned_pts.size(); ++i) {
                const auto& c = _aligned_cols[i];
                glColor3ub(c[0], c[1], c[2]);
                glVertex3f(_aligned_pts[i][0], _aligned_pts[i][1], _aligned_pts[i][2]);
            }
            glEnd();
        }
    }
}

QMatrix4x4 UnifiedViewport3D::viewMatrix() const {
    const float yr = qDegreesToRadians(_yaw);
    const float pr = qDegreesToRadians(_pitch);
    const QVector3D dir(std::cos(pr) * std::sin(yr), std::sin(pr), std::cos(pr) * std::cos(yr));
    const QVector3D eye = _target + dir * _distance;
    float np = std::fmod(_pitch, 360.0f);
    if (np < 0.0f) np += 360.0f;
    const QVector3D up = (np > 90.0f && np < 270.0f) ? QVector3D(0, -1, 0) : QVector3D(0, 1, 0);
    QMatrix4x4 v;
    v.lookAt(eye, _target, up);
    return v;
}

QMatrix4x4 UnifiedViewport3D::projMatrix() const {
    QMatrix4x4 p;
    const float aspect = (height() > 0) ? float(width()) / float(height()) : 1.0f;
    p.perspective(45.0f, aspect, std::max(0.005f, _distance * 0.04f), std::max(10.0f, _distance * 12.0f));
    return p;
}

void UnifiedViewport3D::autoCenter() {
    if (_mode == DisplayMode::LivePointCloud && _cloud_count > 0) {
        double sx = 0, sy = 0, sz = 0;
        for (int i = 0; i < _cloud_count; ++i) {
            sx += _cloud_xyz[i * 3 + 0];
            sy += _cloud_xyz[i * 3 + 1];
            sz += _cloud_xyz[i * 3 + 2];
        }
        _target = QVector3D(sx / _cloud_count, sy / _cloud_count, sz / _cloud_count);
        _distance = 0.85f;
        update();
        return;
    }
    if (_vx.empty() && _fallback_surf_pts.empty()) return;
    float xmin = 1e9f, xmax = -1e9f, ymin = 1e9f, ymax = -1e9f, zmin = 1e9f, zmax = -1e9f;
    if (!_vx.empty()) {
        for (size_t i = 0; i < _vx.size(); ++i) {
            xmin = std::min(xmin, _vx[i]); xmax = std::max(xmax, _vx[i]);
            ymin = std::min(ymin, _vy[i]); ymax = std::max(ymax, _vy[i]);
            zmin = std::min(zmin, _vz[i]); zmax = std::max(zmax, _vz[i]);
        }
    } else {
        for (const auto& sp : _fallback_surf_pts) {
            xmin = std::min(xmin, sp[0]); xmax = std::max(xmax, sp[0]);
            ymin = std::min(ymin, sp[1]); ymax = std::max(ymax, sp[1]);
            zmin = std::min(zmin, sp[2]); zmax = std::max(zmax, sp[2]);
        }
    }
    _target = QVector3D(0.5f * (xmin + xmax), 0.5f * (ymin + ymax), 0.5f * (zmin + zmax));
    const float diag = std::sqrt((xmax - xmin) * (xmax - xmin) +
                                 (ymax - ymin) * (ymax - ymin) +
                                 (zmax - zmin) * (zmax - zmin));
    _distance = std::max(0.10f, diag * 1.75f);
    update();
}

void UnifiedViewport3D::setViewPreset(int preset) {
    if (preset == 0) { _yaw = 25.0f; _pitch = -28.0f; autoCenter(); }
    else if (preset == 1) { _yaw = 0.0f; _pitch = 89.5f; }
    else if (preset == 2) { _yaw = 0.0f; _pitch = 0.0f; }
    else if (preset == 3) { _yaw = 90.0f; _pitch = 0.0f; }
    else if (preset == 4) { _yaw = 45.0f; _pitch = -35.26f; }
    else if (preset == 5) { _yaw = 180.0f; _pitch = 0.0f; }
    else if (preset == 6) { _yaw = -90.0f; _pitch = 0.0f; }
    update();
}

void UnifiedViewport3D::setWireframeMode(bool enabled) { _wireframe = enabled; update(); }
void UnifiedViewport3D::setWhiteBackground(bool enabled) { _white_bg = enabled; update(); }
void UnifiedViewport3D::setShowAxes(bool enabled) { _show_axes = enabled; update(); }

void UnifiedViewport3D::setEraserMode(bool enabled) {
    _eraser_mode = enabled;
    _selecting = false;
    if (_rubber_band) _rubber_band->hide();
    setCursor(enabled ? Qt::CrossCursor : Qt::ArrowCursor);
    update();
}

void UnifiedViewport3D::pushHistory() {
    if (_history.size() >= 20) _history.erase(_history.begin());
    _history.push_back(_faces);
}

bool UnifiedViewport3D::undo() {
    if (_history.empty()) return false;
    _faces = std::move(_history.back());
    _history.pop_back();
    _mesh_dirty = true;
    emit meshChanged(triangleCount());
    update();
    return true;
}

bool UnifiedViewport3D::autoCleanLargestComponent() {
    if (_faces.empty()) return false;
    CanonicalMesh m = exportCanonicalMesh();
    pushHistory();
    const int removed = m.keepLargestConnectedComponent();
    if (removed <= 0) {
        _history.pop_back();
        emit statusMessage("Mesh đã là 1 khối liên thông sạch!");
        return false;
    }
    setCanonicalMesh(m, false, true);
    emit statusMessage(QString("Đã lọc bỏ %1 tam giác rời.").arg(removed));
    return true;
}

void UnifiedViewport3D::eraseInScreenRect(const QRect& rect) {
    if (_faces.empty()) return;
    const QMatrix4x4 mvp = projMatrix() * viewMatrix();
    const int W = width(), H = height();
    std::vector<uint8_t> in_box(_vx.size(), 0);
    for (size_t i = 0; i < _vx.size(); ++i) {
        const QVector4D clip = mvp * QVector4D(_vx[i], _vy[i], _vz[i], 1.0f);
        if (clip.w() <= 0.0f) continue;
        const int sx = static_cast<int>(((clip.x() / clip.w()) + 1.0f) * 0.5f * W);
        const int sy = static_cast<int>((1.0f - (clip.y() / clip.w())) * 0.5f * H);
        if (rect.contains(sx, sy)) in_box[i] = 1;
    }

    std::vector<uint32_t> kept;
    kept.reserve(_faces.size());
    int removed = 0;
    for (size_t t = 0; t + 2 < _faces.size(); t += 3) {
        if (in_box[_faces[t]] || in_box[_faces[t + 1]] || in_box[_faces[t + 2]]) {
            ++removed;
        } else {
            kept.push_back(_faces[t]);
            kept.push_back(_faces[t + 1]);
            kept.push_back(_faces[t + 2]);
        }
    }
    if (removed > 0) {
        pushHistory();
        _faces = std::move(kept);
        _mesh_dirty = true;
        emit meshChanged(triangleCount());
        emit statusMessage(QString("Đã tẩy %1 tam giác (còn %2).").arg(removed).arg(triangleCount()));
        update();
    }
}

void UnifiedViewport3D::mousePressEvent(QMouseEvent* e) {
    _last_mouse = e->pos();
    if (_mode == DisplayMode::Mesh3D && _eraser_mode && e->button() == Qt::LeftButton) {
        _selecting = true;
        _sel_start = e->pos();
        _rubber_band->setGeometry(QRect(_sel_start, QSize()));
        _rubber_band->show();
        return;
    }
    if (e->button() == Qt::LeftButton) _rotating = true;
    if (e->button() == Qt::RightButton) _panning = true;
}

void UnifiedViewport3D::mouseMoveEvent(QMouseEvent* e) {
    if (_selecting) {
        _rubber_band->setGeometry(QRect(_sel_start, e->pos()).normalized());
        return;
    }
    const QPoint d = e->pos() - _last_mouse;
    _last_mouse = e->pos();
    if (_rotating) {
        _yaw += d.x() * 0.45f;
        _pitch += d.y() * 0.45f;
        update();
    } else if (_panning) {
        const float scale = _distance * 0.0012f;
        _target.setX(_target.x() - d.x() * scale);
        _target.setY(_target.y() + d.y() * scale);
        update();
    }
}

void UnifiedViewport3D::mouseReleaseEvent(QMouseEvent* e) {
    if (_selecting && e->button() == Qt::LeftButton) {
        _selecting = false;
        _rubber_band->hide();
        const QRect r = QRect(_sel_start, e->pos()).normalized();
        if (r.width() > 3 && r.height() > 3) eraseInScreenRect(r);
        return;
    }
    if (e->button() == Qt::LeftButton) _rotating = false;
    if (e->button() == Qt::RightButton) _panning = false;
}

void UnifiedViewport3D::wheelEvent(QWheelEvent* e) {
    const float steps = static_cast<float>(e->angleDelta().y()) / 120.0f;
    if (steps != 0.0f) {
        _distance = std::clamp(_distance * std::pow(0.86f, steps), 0.02f, 25.0f);
        update();
    }
}

void UnifiedViewport3D::keyPressEvent(QKeyEvent* e) {
    if (e->key() == Qt::Key_C) autoCenter();
}

} // namespace z2c
