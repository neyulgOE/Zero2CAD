#pragma once

#include "z2c/hal/CanonicalMesh.h"
#include "z2c/hal/RgbdFrame.h"

#include <QMatrix4x4>
#include <QOpenGLFunctions>
#include <QOpenGLWidget>
#include <QPoint>
#include <QRubberBand>
#include <QVector3D>
#include <cstdint>
#include <vector>

namespace z2c {

// Unified OpenGL 3D Viewport combining PointCloudWidget + MeshViewerWidget + Viewport3D:
// Supports Live Point Cloud, Live Growing TSDF Mesh (with coverage heatmap), Rubber-Band Eraser, and 20-step Undo.
class UnifiedViewport3D : public QOpenGLWidget, protected QOpenGLFunctions {
    Q_OBJECT
public:
    enum class DisplayMode {
        LivePointCloud = 0,
        Mesh3D = 1
    };

    explicit UnifiedViewport3D(QWidget* parent = nullptr);
    ~UnifiedViewport3D() override;

    void setDisplayMode(DisplayMode mode);
    DisplayMode displayMode() const noexcept { return _mode; }

    // Live RGB-D point cloud upload
    void updatePointCloudFromRgbd(const RgbdFrame& frame, int stride = 2);

    // Mesh operations
    void setCanonicalMesh(const CanonicalMesh& mesh, bool reset_history = false, bool auto_center = false);
    CanonicalMesh exportCanonicalMesh() const;
    bool loadMeshFile(const QString& path);
    bool savePlyFile(const QString& path) const;
    bool saveObjFile(const QString& path) const;

    bool autoCleanLargestComponent();
    bool undo();
    void setEraserMode(bool enabled);
    bool eraserMode() const noexcept { return _eraser_mode; }
    void setWireframeMode(bool enabled);
    void setWhiteBackground(bool enabled);
    void setViewPreset(int preset); // 0=Reset, 1=Top, 2=Front, 3=Side, 4=Iso
    void autoCenter();

    int triangleCount() const noexcept { return static_cast<int>(_faces.size() / 3); }
    int vertexCount() const noexcept { return static_cast<int>(_vx.size()); }
    bool hasMesh() const noexcept { return !_faces.empty(); }

signals:
    void meshChanged(int triangles);
    void statusMessage(const QString& msg);

protected:
    void initializeGL() override;
    void resizeGL(int w, int h) override;
    void paintGL() override;
    void mousePressEvent(QMouseEvent* e) override;
    void mouseMoveEvent(QMouseEvent* e) override;
    void mouseReleaseEvent(QMouseEvent* e) override;
    void wheelEvent(QWheelEvent* e) override;
    void keyPressEvent(QKeyEvent* e) override;

private:
    void uploadMeshBuffers();
    void uploadCloudBuffers();
    void eraseInScreenRect(const QRect& rect);
    void pushHistory();
    void drawGrid(float scale = 0.5f);
    QMatrix4x4 viewMatrix() const;
    QMatrix4x4 projMatrix() const;

    DisplayMode _mode = DisplayMode::LivePointCloud;
    bool _white_bg = false;
    bool _wireframe = false;
    bool _eraser_mode = false;
    bool _selecting = false;
    QPoint _sel_start;
    QRubberBand* _rubber_band = nullptr;

    // Live Point Cloud buffers
    std::vector<float> _cloud_xyz;
    std::vector<uint8_t> _cloud_rgb;
    int _cloud_count = 0;
    bool _cloud_dirty = false;
    GLuint _vbo_cloud_xyz = 0;
    GLuint _vbo_cloud_rgb = 0;

    // Mesh buffers & Undo stack
    std::vector<float> _vx, _vy, _vz;
    std::vector<float> _vnx, _vny, _vnz;
    std::vector<uint8_t> _vr, _vg, _vb;
    std::vector<uint32_t> _faces;
    std::vector<std::vector<uint32_t>> _history;
    bool _mesh_dirty = false;
    GLuint _vbo_mesh_xyz = 0;
    GLuint _vbo_mesh_nrm = 0;
    GLuint _vbo_mesh_rgb = 0;
    GLuint _ebo_mesh = 0;

    // Orbit camera
    float _yaw = 25.0f;
    float _pitch = -28.0f;
    float _distance = 0.65f;
    QVector3D _target{0.0f, 0.0f, 0.0f};
    QPoint _last_mouse;
    bool _rotating = false;
    bool _panning = false;
};

} // namespace z2c
