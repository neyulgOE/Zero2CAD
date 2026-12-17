#include "z2c/hal/MuJoCoSimSource.h"
#include "z2c/hal/CanonicalMesh.h"

#ifdef Z2C_HAS_MUJOCO
#include <EGL/egl.h>
#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>
#endif

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace z2c {

namespace {

constexpr double kPi = 3.14159265358979323846;
std::atomic<uint64_t> g_mujoco_instance_seq{1};

long long currentProcessId() {
#ifdef _WIN32
    return static_cast<long long>(_getpid());
#else
    return static_cast<long long>(getpid());
#endif
}

#ifdef Z2C_HAS_MUJOCO
void mat33ToQuatWxyz(const cv::Matx33d& R, double q[4]) {
    const double tr = R(0, 0) + R(1, 1) + R(2, 2);
    if (tr > 0.0) {
        const double s = std::sqrt(tr + 1.0) * 2.0;
        q[0] = 0.25 * s;
        q[1] = (R(2, 1) - R(1, 2)) / s;
        q[2] = (R(0, 2) - R(2, 0)) / s;
        q[3] = (R(1, 0) - R(0, 1)) / s;
    } else if (R(0, 0) > R(1, 1) && R(0, 0) > R(2, 2)) {
        const double s = std::sqrt(1.0 + R(0, 0) - R(1, 1) - R(2, 2)) * 2.0;
        q[0] = (R(2, 1) - R(1, 2)) / s;
        q[1] = 0.25 * s;
        q[2] = (R(0, 1) + R(1, 0)) / s;
        q[3] = (R(0, 2) + R(2, 0)) / s;
    } else if (R(1, 1) > R(2, 2)) {
        const double s = std::sqrt(1.0 + R(1, 1) - R(0, 0) - R(2, 2)) * 2.0;
        q[0] = (R(0, 2) - R(2, 0)) / s;
        q[1] = (R(0, 1) + R(1, 0)) / s;
        q[2] = 0.25 * s;
        q[3] = (R(1, 2) + R(2, 1)) / s;
    } else {
        const double s = std::sqrt(1.0 + R(2, 2) - R(0, 0) - R(1, 1)) * 2.0;
        q[0] = (R(1, 0) - R(0, 1)) / s;
        q[1] = (R(0, 2) + R(2, 0)) / s;
        q[2] = (R(1, 2) + R(2, 1)) / s;
        q[3] = 0.25 * s;
    }
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n > 1e-12) {
        for (int i = 0; i < 4; ++i) q[i] /= n;
    }
}
#endif

cv::Matx33d rpyDegToMat33(double roll_deg, double pitch_deg, double yaw_deg) {
    const double rx = roll_deg * kPi / 180.0;
    const double ry = pitch_deg * kPi / 180.0;
    const double rz = yaw_deg * kPi / 180.0;
    const cv::Matx33d Rx(1, 0, 0, 0, std::cos(rx), -std::sin(rx), 0, std::sin(rx), std::cos(rx));
    const cv::Matx33d Ry(std::cos(ry), 0, std::sin(ry), 0, 1, 0, -std::sin(ry), 0, std::cos(ry));
    const cv::Matx33d Rz(std::cos(rz), -std::sin(rz), 0, std::sin(rz), std::cos(rz), 0, 0, 0, 1);
    return Rz * Ry * Rx;
}

} // namespace

struct MuJoCoSimSource::Impl {
    int width = 848;
    int height = 480;
    CameraIntrinsics intr;
    bool opened = false;

    std::string temp_prefix;
    std::string stl_path;
    std::string xml_path;
    std::string tex_path;
    std::string mesh_label = "VirtualTarget";
    cv::Vec3d bmin{-0.04, -0.04, -0.05};
    cv::Vec3d bmax{ 0.04,  0.04,  0.05};
    cv::Vec3d canon_offset{0.0, 0.0, 0.0};

    cv::Matx33d target_R = cv::Matx33d::eye();
    cv::Vec3d target_t{0.0, 0.0, 0.0};
    double cam_height_m = 0.95;
    double cam_dist_m = 0.65;
    double cam_azimuth_deg = 0.0;
    double cam_pan_x_m = 0.0;
    double occlusion_pct = 0.0;
    std::string last_err;

#ifdef Z2C_HAS_MUJOCO
    enum class GLBackend { None, GLFW, EGL };
    GLBackend backend = GLBackend::None;
    GLFWwindow* glfw_win = nullptr;
    EGLDisplay egl_dpy = EGL_NO_DISPLAY;
    EGLConfig egl_cfg = nullptr;
    EGLContext egl_ctx = EGL_NO_CONTEXT;
    EGLSurface egl_surf = EGL_NO_SURFACE;
    bool egl_inited = false;

    mjModel* m = nullptr;
    mjData* d = nullptr;
    mjvScene scn;
    mjvCamera cam;
    mjvOption opt;
    mjrContext con;
    bool mj_inited = false;

    std::vector<uint8_t> rgb_buf;
    std::vector<float> depth_buf;
#endif

    Impl(int w, int h) : width(w), height(h) {
        const uint64_t seq = g_mujoco_instance_seq.fetch_add(1, std::memory_order_relaxed);
        temp_prefix = (fs::temp_directory_path() /
                       ("z2c_mujoco_" + std::to_string(currentProcessId()) + "_" + std::to_string(seq)))
                          .string();
        const double fy = 0.5 * static_cast<double>(h) / std::tan(29.0 * kPi / 180.0);
        intr = CameraIntrinsics(w, h, fy, fy, 0.5 * w, 0.5 * h, 0.001);
#ifdef Z2C_HAS_MUJOCO
        mjv_defaultCamera(&cam);
        mjv_defaultOption(&opt);
        mjv_defaultScene(&scn);
        mjr_defaultContext(&con);
#endif
    }

    ~Impl() {
        cleanup();
        std::error_code ec;
        if (!stl_path.empty()) {
            fs::remove(stl_path, ec);
            stl_path.clear();
        }
        if (!xml_path.empty()) {
            fs::remove(xml_path, ec);
            xml_path.clear();
        }
    }

    bool isFloorObj() const {
        const double diag = cv::norm(bmax - bmin);
        if (diag > 0.55) return true;
        std::string u = mesh_label;
        std::transform(u.begin(), u.end(), u.begin(), ::toupper);
        return (u.find("TABLE") != std::string::npos ||
                u.find("PALLET") != std::string::npos ||
                u.find("RACK") != std::string::npos);
    }

#ifdef Z2C_HAS_MUJOCO
    bool initGL() {
        if (!glfw_win && glfwInit()) {
            glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
            glfwWindowHint(GLFW_DOUBLEBUFFER, GLFW_FALSE);
            glfwWindowHint(GLFW_CLIENT_API, GLFW_OPENGL_API);
            glfw_win = glfwCreateWindow(width, height, "Zero2CAD_MuJoCo_Offscreen", nullptr, nullptr);
        }
        if (glfw_win) {
            glfwMakeContextCurrent(glfw_win);
            backend = GLBackend::GLFW;
            rgb_buf.resize(static_cast<size_t>(width) * height * 3);
            depth_buf.resize(static_cast<size_t>(width) * height);
            return true;
        }

        if (!egl_inited) {
            auto tryInitEglDisplay = [&](EGLDisplay cand_dpy) -> bool {
                if (cand_dpy == EGL_NO_DISPLAY) return false;
                EGLint maj = 0, minv = 0;
                if (eglInitialize(cand_dpy, &maj, &minv) != EGL_TRUE) return false;
                const EGLint attribs[] = {
                    EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
                    EGL_DEPTH_SIZE, 24, EGL_STENCIL_SIZE, 8,
                    EGL_COLOR_BUFFER_TYPE, EGL_RGB_BUFFER,
                    EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE
                };
                EGLint ncfg = 0;
                EGLConfig cand_cfg = nullptr;
                if (eglChooseConfig(cand_dpy, attribs, &cand_cfg, 1, &ncfg) != EGL_TRUE || ncfg <= 0) {
                    eglTerminate(cand_dpy);
                    return false;
                }
                eglBindAPI(EGL_OPENGL_API);
                EGLContext cand_ctx = eglCreateContext(cand_dpy, cand_cfg, EGL_NO_CONTEXT, nullptr);
                if (cand_ctx == EGL_NO_CONTEXT) {
                    eglTerminate(cand_dpy);
                    return false;
                }
                egl_dpy = cand_dpy;
                egl_cfg = cand_cfg;
                egl_ctx = cand_ctx;
                return true;
            };

            egl_inited = tryInitEglDisplay(eglGetDisplay(EGL_DEFAULT_DISPLAY));
            if (!egl_inited) {
                using PFN_eglQueryDevicesEXT = EGLBoolean (*)(EGLint, void**, EGLint*);
                using PFN_eglGetPlatformDisplayEXT = EGLDisplay (*)(EGLenum, void*, const EGLint*);
                constexpr EGLenum kEglPlatformDeviceExt = 0x313F;
                auto queryDevices = reinterpret_cast<PFN_eglQueryDevicesEXT>(eglGetProcAddress("eglQueryDevicesEXT"));
                auto getPlatformDpy = reinterpret_cast<PFN_eglGetPlatformDisplayEXT>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
                if (queryDevices && getPlatformDpy) {
                    void* devices[8] = {};
                    EGLint num_devs = 0;
                    if (queryDevices(8, devices, &num_devs) == EGL_TRUE) {
                        for (EGLint di = 0; di < num_devs && !egl_inited; ++di) {
                            egl_inited = tryInitEglDisplay(getPlatformDpy(kEglPlatformDeviceExt, devices[di], nullptr));
                        }
                    }
                }
            }
        }
        if (egl_inited) {
            if (eglMakeCurrent(egl_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, egl_ctx) == EGL_TRUE) {
                backend = GLBackend::EGL;
                rgb_buf.resize(static_cast<size_t>(width) * height * 3);
                depth_buf.resize(static_cast<size_t>(width) * height);
                return true;
            }
            const EGLint pb[] = {EGL_WIDTH, width, EGL_HEIGHT, height, EGL_NONE};
            egl_surf = eglCreatePbufferSurface(egl_dpy, egl_cfg, pb);
            if (egl_surf != EGL_NO_SURFACE && eglMakeCurrent(egl_dpy, egl_surf, egl_surf, egl_ctx) == EGL_TRUE) {
                backend = GLBackend::EGL;
                rgb_buf.resize(static_cast<size_t>(width) * height * 3);
                depth_buf.resize(static_cast<size_t>(width) * height);
                return true;
            }
        }
        last_err = "Không thể khởi tạo ngữ cảnh OpenGL (GLFW/EGL) cho MuJoCo.";
        return false;
    }

    void makeCurrent() {
        if (backend == GLBackend::GLFW && glfw_win) {
            glfwMakeContextCurrent(glfw_win);
        } else if (backend == GLBackend::EGL && egl_inited) {
            eglMakeCurrent(egl_dpy, egl_surf, egl_surf, egl_ctx);
        }
    }

    std::string buildXml(double fovy_deg) const {
        const bool floor_obj = isFloorObj();
        const double table_h = floor_obj ? 0.0 : 0.75;
        const double base_z = table_h - bmin[2];
        const double obj_diag = std::max(0.06, cv::norm(bmax - bmin));
        const double occ_r = std::max(0.065, 0.70 * obj_diag);
        const double occ_h = std::max(0.095, 0.90 * obj_diag);

        bool use_tex = false;
        bool is_grid_2x3 = false;
        if (!tex_path.empty() && fs::exists(tex_path)) {
            cv::Mat tex_probe = cv::imread(tex_path, cv::IMREAD_UNCHANGED);
            if (!tex_probe.empty() && tex_probe.cols > 0 && tex_probe.rows > 0) {
                use_tex = true;
                is_grid_2x3 = (tex_probe.cols * 2 == tex_probe.rows * 3);
            }
        }

        std::ostringstream ss;
        ss << "<mujoco model='z2c_virtual_cam'>\n"
           << "  <compiler angle='degree' coordinate='local'/>\n"
           << "  <statistic extent='1.0' center='0 0 0.8'/>\n"
           << "  <visual>\n"
           << "    <global offwidth='" << width << "' offheight='" << height << "'/>\n"
           << "    <map znear='0.05' zfar='3.50'/>\n"
           << "    <quality shadowsize='512' offsamples='0'/>\n"
           << "    <headlight ambient='0.34 0.34 0.34' diffuse='0.36 0.36 0.36' specular='0.12 0.12 0.12'/>\n"
           << "  </visual>\n"
           << "  <asset>\n"
           << "    <texture name='floor_tex' type='2d' builtin='checker' rgb1='0.24 0.26 0.29' rgb2='0.18 0.20 0.23' width='512' height='512'/>\n"
           << "    <material name='floor_mat' texture='floor_tex' texrepeat='12 12' roughness='0.8'/>\n"
           << "    <material name='table_mat' rgba='0.72 0.74 0.77 1' roughness='0.5' specular='0.12'/>\n"
           << "    <material name='metal_mat' rgba='0.28 0.30 0.33 1' roughness='0.3' specular='0.6'/>\n";
        if (use_tex) {
            if (is_grid_2x3) {
                ss << "    <texture name='target_tex' type='cube' gridsize='2 3' gridlayout='RLUDFB' file='" << tex_path << "'/>\n";
            } else {
                ss << "    <texture name='target_tex' type='cube' file='" << tex_path << "'/>\n";
            }
            ss << "    <material name='target_mat' texture='target_tex' specular='0.25' shininess='0.20' rgba='1 1 1 1'/>\n";
        } else {
            ss << "    <material name='target_mat' specular='0.42' shininess='0.35' rgba='0.20 0.62 0.86 1'/>\n";
        }
        if (!stl_path.empty()) {
            ss << "    <mesh name='target_mesh' file='" << stl_path << "' scale='1 1 1'/>\n";
        }
        ss << "  </asset>\n"
           << "  <worldbody>\n"
           << "    <geom name='floor' type='plane' size='5 5 0.1' pos='0 0 0' material='floor_mat'/>\n"
           << "    <light directional='true' castshadow='true' pos='0.2 -1.0 2.4' dir='-0.1 0.6 -1' diffuse='0.48 0.48 0.48'/>\n"
           << "    <light directional='true' castshadow='false' pos='-1.0 0.2 2.0' dir='0.6 -0.2 -0.8' diffuse='0.32 0.32 0.32'/>\n"
           << "    <light directional='true' castshadow='false' pos='0.8 0.6 2.0' dir='-0.4 -0.4 -0.8' diffuse='0.24 0.24 0.24'/>\n";
        if (!floor_obj) {
            ss << "    <body name='worktable' pos='0 0 0'>\n"
               << "      <geom name='table_top' type='box' size='0.50 0.35 0.02' pos='0 0 0.73' material='table_mat'/>\n"
               << "      <geom name='leg1' type='cylinder' size='0.022 0.355' pos=' 0.45  0.30 0.355' material='metal_mat'/>\n"
               << "      <geom name='leg2' type='cylinder' size='0.022 0.355' pos='-0.45  0.30 0.355' material='metal_mat'/>\n"
               << "      <geom name='leg3' type='cylinder' size='0.022 0.355' pos=' 0.45 -0.30 0.355' material='metal_mat'/>\n"
               << "      <geom name='leg4' type='cylinder' size='0.022 0.355' pos='-0.45 -0.30 0.355' material='metal_mat'/>\n"
               << "    </body>\n";
        }
        ss << "    <body name='target_body' pos='0 0 " << base_z << "' quat='1 0 0 0'>\n";
        if (!stl_path.empty()) {
            ss << "      <geom name='target_geom' type='mesh' mesh='target_mesh' material='target_mat'/>\n";
        } else {
            ss << "      <geom name='target_geom' type='box' size='0.04 0.04 0.06' material='target_mat'/>\n";
        }
        ss << "    </body>\n"
           << "    <body name='occluder_body' pos='100 100 100'>\n"
           << "      <geom name='occluder_geom' type='cylinder' size='" << occ_r << " " << occ_h << "' rgba='0.86 0.58 0.22 1'/>\n"
           << "    </body>\n"
           << "    <body name='camera_rig' pos='0 -0.65 0.98'>\n"
           << "      <camera name='d435if_cam' pos='0 0.02 0' mode='targetbody' target='target_body' fovy='" << fovy_deg << "'/>\n"
           << "    </body>\n"
           << "  </worldbody>\n"
           << "</mujoco>\n";
        return ss.str();
    }

    void updateKinematics() {
        if (!m || !d) return;
        const bool floor_obj = isFloorObj();
        const double table_h = floor_obj ? 0.0 : 0.75;

        // Orientation-aware tabletop seating: lowest rotated bounding-box corner rests flush on table_h
        double min_rot_z = 1e9;
        double max_rot_z = -1e9;
        for (int ix = 0; ix < 2; ++ix) {
            for (int iy = 0; iy < 2; ++iy) {
                for (int iz = 0; iz < 2; ++iz) {
                    const cv::Vec3d corner(ix ? bmax[0] : bmin[0],
                                           iy ? bmax[1] : bmin[1],
                                           iz ? bmax[2] : bmin[2]);
                    const double rz = (target_R * corner)[2];
                    min_rot_z = std::min(min_rot_z, rz);
                    max_rot_z = std::max(max_rot_z, rz);
                }
            }
        }
        const double base_z = table_h - min_rot_z;
        const double center_z = base_z + 0.5 * (min_rot_z + max_rot_z);

        const int tid = mj_name2id(m, mjOBJ_BODY, "target_body");
        if (tid >= 0) {
            m->body_pos[3 * tid + 0] = target_t[0];
            m->body_pos[3 * tid + 1] = target_t[1];
            m->body_pos[3 * tid + 2] = base_z + target_t[2];
            double q[4];
            mat33ToQuatWxyz(target_R, q);
            for (int k = 0; k < 4; ++k) m->body_quat[4 * tid + k] = q[k];
        }

        const double cz = std::clamp(cam_height_m, 0.12, 1.85);
        const double hdist = std::max(floor_obj ? 0.85 : 0.24, cam_dist_m);
        const double az = cam_azimuth_deg * kPi / 180.0;
        const double cx = target_t[0] + cam_pan_x_m + hdist * std::sin(az);
        const double cy = target_t[1] - hdist * std::cos(az);

        const int cid = mj_name2id(m, mjOBJ_BODY, "camera_rig");
        if (cid >= 0) {
            m->body_pos[3 * cid + 0] = cx;
            m->body_pos[3 * cid + 1] = cy;
            m->body_pos[3 * cid + 2] = cz;

            const double look_yaw = -az * 180.0 / kPi;
            const double look_pitch = std::atan2(center_z - cz, hdist) * 180.0 / kPi;
            const cv::Matx33d R_rig = rpyDegToMat33(look_pitch, 0.0, look_yaw);
            double q_rig[4];
            mat33ToQuatWxyz(R_rig, q_rig);
            for (int k = 0; k < 4; ++k) m->body_quat[4 * cid + k] = q_rig[k];
        }

        const int oid = mj_name2id(m, mjOBJ_BODY, "occluder_body");
        if (oid >= 0) {
            if (occlusion_pct > 0.5) {
                const double obj_diag = std::max(0.06, cv::norm(bmax - bmin));
                const double r_obj = std::max(0.04, 0.5 * obj_diag);
                const double occ_r = std::max(0.065, 0.70 * obj_diag);
                const cv::Vec3d p_tgt(target_t[0], target_t[1], center_z + target_t[2]);
                const cv::Vec3d p_cam_w(cx, cy, cz);
                const cv::Vec3d v_los = p_cam_w - p_tgt;
                const double los_len = std::max(0.15, cv::norm(v_los));
                const cv::Vec3d dir_los = v_los * (1.0 / los_len);

                // Place occluder squarely on the 3D camera-to-target line of sight
                const double fwd_min = r_obj + occ_r + 0.025;
                const double fwd_max = std::max(fwd_min, los_len - 0.14);
                const double fwd = std::clamp(0.40 * los_len, fwd_min, fwd_max);
                const cv::Vec3d p_los = p_tgt + fwd * dir_los;

                double lat_shift = 0.0;
                if (occlusion_pct <= 60.0) {
                    lat_shift = (1.0 - occlusion_pct / 60.0) * (r_obj + occ_r) + 0.25 * occ_r;
                } else if (occlusion_pct < 95.0) {
                    lat_shift = (1.0 - (occlusion_pct - 60.0) / 35.0) * (0.25 * occ_r);
                }
                const cv::Vec3d u_lat(std::cos(az), std::sin(az), 0.0);
                const cv::Vec3d p_occ = p_los + lat_shift * u_lat;
                m->body_pos[3 * oid + 0] = p_occ[0];
                m->body_pos[3 * oid + 1] = p_occ[1];
                m->body_pos[3 * oid + 2] = p_occ[2];
            } else {
                m->body_pos[3 * oid + 0] = 100.0;
                m->body_pos[3 * oid + 1] = 100.0;
                m->body_pos[3 * oid + 2] = 100.0;
            }
        }
        mj_forward(m, d);
    }
#endif

    void cleanup() {
#ifdef Z2C_HAS_MUJOCO
        makeCurrent();
        if (mj_inited) {
            mjr_freeContext(&con);
            mjv_freeScene(&scn);
            if (d) mj_deleteData(d);
            if (m) mj_deleteModel(m);
            d = nullptr;
            m = nullptr;
            mj_inited = false;
        }
        if (glfw_win) {
            glfwDestroyWindow(glfw_win);
            glfw_win = nullptr;
        }
        if (egl_inited) {
            if (egl_surf != EGL_NO_SURFACE) eglDestroySurface(egl_dpy, egl_surf);
            if (egl_ctx != EGL_NO_CONTEXT) eglDestroyContext(egl_dpy, egl_ctx);
            eglTerminate(egl_dpy);
            egl_surf = EGL_NO_SURFACE;
            egl_ctx = EGL_NO_CONTEXT;
            egl_inited = false;
        }
        backend = GLBackend::None;
#endif
        if (!xml_path.empty()) {
            std::error_code ec;
            fs::remove(xml_path, ec);
            xml_path.clear();
        }
        opened = false;
    }
};

MuJoCoSimSource::MuJoCoSimSource(int width, int height)
    : _impl(std::make_unique<Impl>(width, height)) {}

MuJoCoSimSource::~MuJoCoSimSource() = default;

bool MuJoCoSimSource::loadTargetMesh(const std::string& mesh_path, const std::string& tex_path) {
    CanonicalMesh mesh;
    if (!mesh.loadFromFile(mesh_path) || mesh.empty()) {
        _impl->last_err = "Không thể đọc tệp lưới CAD: " + mesh_path;
        return false;
    }

    // Scale raw mm meshes to meters while keeping canonical origin exact (guard negative "not found" sentinel!)
    const bool is_canonical_ply = (mesh_path.find("_mesh.ply") != std::string::npos);
    double unit_scale = CanonicalMesh::detectUnitScaleFromSidecar(mesh_path);
    if (unit_scale <= 0.0) {
        unit_scale = (!is_canonical_ply && mesh.bounding_diag_m > 5.0) ? 0.001 : 1.0;
    }
    if (std::abs(unit_scale - 1.0) > 1e-9) {
        for (auto& v : mesh.vertices) v *= unit_scale;
        mesh.updateBounds();
        mesh.computeNormals();
    }

    if (!is_canonical_ply) {
        // Center XY so target stands squarely on worktable, and record Area-Weighted Centroid offset
        const double cx = 0.5 * (mesh.bbox_min[0] + mesh.bbox_max[0]);
        const double cy = 0.5 * (mesh.bbox_min[1] + mesh.bbox_max[1]);
        for (auto& v : mesh.vertices) {
            v[0] -= cx;
            v[1] -= cy;
        }
        mesh.updateBounds();
        mesh.computeNormals();
        _impl->canon_offset = mesh.computeAreaWeightedCentroid();
    } else {
        _impl->canon_offset = cv::Vec3d(0.0, 0.0, 0.0);
    }

    _impl->bmin = mesh.bbox_min;
    _impl->bmax = mesh.bbox_max;
    _impl->mesh_label = fs::path(mesh_path).stem().string();
    _impl->tex_path = tex_path;

    const std::string safe_stl = _impl->temp_prefix + "_target.stl";
    if (!mesh.saveBinaryStl(safe_stl, 160000)) {
        _impl->last_err = "Không thể ghi STL tạm cho MuJoCo.";
        return false;
    }
    _impl->stl_path = safe_stl;

    if (_impl->isFloorObj()) {
        _impl->cam_height_m = 0.42;
        _impl->cam_dist_m = 1.35;
    } else {
        _impl->cam_height_m = 0.95;
        _impl->cam_dist_m = std::clamp(cv::norm(_impl->bmax - _impl->bmin) * 3.0, 0.48, 0.85);
    }

    if (_impl->opened) {
        close();
        return open();
    }
    return true;
}

bool MuJoCoSimSource::open() {
#ifdef Z2C_HAS_MUJOCO
    if (_impl->opened) return true;
    if (!_impl->initGL()) return false;

    const double fovy = 2.0 * std::atan(static_cast<double>(_impl->height) / (2.0 * _impl->intr.fy)) * 180.0 / kPi;
    const std::string xml = _impl->buildXml(fovy);
    _impl->xml_path = _impl->temp_prefix + "_scene.xml";
    {
        std::ofstream ofs(_impl->xml_path);
        ofs << xml;
    }

    char err[1024] = {};
    _impl->m = mj_loadXML(_impl->xml_path.c_str(), nullptr, err, sizeof(err));
    if (!_impl->m) {
        _impl->last_err = std::string("MuJoCo XML error: ") + err;
        return false;
    }
    _impl->d = mj_makeData(_impl->m);
    mjv_makeScene(_impl->m, &_impl->scn, 2000);
    mjr_makeContext(_impl->m, &_impl->con, mjFONTSCALE_150);

    const int cam_id = mj_name2id(_impl->m, mjOBJ_CAMERA, "d435if_cam");
    if (cam_id >= 0) {
        _impl->cam.type = mjCAMERA_FIXED;
        _impl->cam.fixedcamid = cam_id;
    }
    _impl->mj_inited = true;
    _impl->opened = true;
    _impl->updateKinematics();
    return true;
#else
    _impl->last_err = "Bản dựng chưa liên kết thư viện libmujoco.so.";
    return false;
#endif
}

void MuJoCoSimSource::close() { _impl->cleanup(); }
bool MuJoCoSimSource::isOpen() const { return _impl->opened; }
CameraIntrinsics MuJoCoSimSource::intrinsics() const { return _impl->intr; }
std::string MuJoCoSimSource::deviceName() const { return "MuJoCo Virtual 3D (" + _impl->mesh_label + ")"; }
bool MuJoCoSimSource::isFloorStandingObject() const { return _impl->isFloorObj(); }
std::string MuJoCoSimSource::lastErrorMessage() const { return _impl->last_err; }

void MuJoCoSimSource::setCameraOrbitPose(double height_m, double distance_m, double azimuth_deg, double pan_x_m) {
    _impl->cam_height_m = std::clamp(height_m, 0.12, 1.85);
    _impl->cam_dist_m = std::clamp(distance_m, 0.24, 3.00);
    _impl->cam_azimuth_deg = std::clamp(azimuth_deg, -180.0, 180.0);
    _impl->cam_pan_x_m = std::clamp(pan_x_m, -0.80, 0.80);
#ifdef Z2C_HAS_MUJOCO
    if (_impl->mj_inited) _impl->updateKinematics();
#endif
}

void MuJoCoSimSource::getCameraOrbitPose(double& h, double& d, double& az, double& px) const {
    h = _impl->cam_height_m;
    d = _impl->cam_dist_m;
    az = _impl->cam_azimuth_deg;
    px = _impl->cam_pan_x_m;
}

void MuJoCoSimSource::setTargetRotationRpyDeg(double roll_deg, double pitch_deg, double yaw_deg) {
    _impl->target_R = rpyDegToMat33(roll_deg, pitch_deg, yaw_deg);
#ifdef Z2C_HAS_MUJOCO
    if (_impl->mj_inited) _impl->updateKinematics();
#endif
}

void MuJoCoSimSource::setTargetOffsetXY(double x_m, double y_m) {
    _impl->target_t[0] = x_m;
    _impl->target_t[1] = y_m;
#ifdef Z2C_HAS_MUJOCO
    if (_impl->mj_inited) _impl->updateKinematics();
#endif
}

void MuJoCoSimSource::setOcclusionPercent(double pct) {
    _impl->occlusion_pct = std::clamp(pct, 0.0, 100.0);
#ifdef Z2C_HAS_MUJOCO
    if (_impl->mj_inited) _impl->updateKinematics();
#endif
}

void MuJoCoSimSource::getGroundTruthPose(cv::Matx33d& out_R, cv::Vec3d& out_t) const {
#ifdef Z2C_HAS_MUJOCO
    if (_impl->m && _impl->d) {
        const int cid = mj_name2id(_impl->m, mjOBJ_CAMERA, "d435if_cam");
        const int tid = mj_name2id(_impl->m, mjOBJ_BODY, "target_body");
        if (cid >= 0 && tid >= 0) {
            const cv::Vec3d p_cam(_impl->d->cam_xpos[3 * cid + 0],
                                  _impl->d->cam_xpos[3 * cid + 1],
                                  _impl->d->cam_xpos[3 * cid + 2]);
            const cv::Vec3d p_body(_impl->d->xpos[3 * tid + 0],
                                   _impl->d->xpos[3 * tid + 1],
                                   _impl->d->xpos[3 * tid + 2]);

            const cv::Vec3d c_right(_impl->d->cam_xmat[9 * cid + 0],
                                    _impl->d->cam_xmat[9 * cid + 3],
                                    _impl->d->cam_xmat[9 * cid + 6]);
            const cv::Vec3d c_up(_impl->d->cam_xmat[9 * cid + 1],
                                 _impl->d->cam_xmat[9 * cid + 4],
                                 _impl->d->cam_xmat[9 * cid + 7]);
            const cv::Vec3d c_back(_impl->d->cam_xmat[9 * cid + 2],
                                   _impl->d->cam_xmat[9 * cid + 5],
                                   _impl->d->cam_xmat[9 * cid + 8]);

            // OpenCV Optical Frame: +X right, +Y down (-c_up), +Z forward (-c_back)
            const cv::Matx33d R_wc(
                c_right[0], -c_up[0], -c_back[0],
                c_right[1], -c_up[1], -c_back[1],
                c_right[2], -c_up[2], -c_back[2]
            );
            const cv::Matx33d R_wo(
                _impl->d->xmat[9 * tid + 0], _impl->d->xmat[9 * tid + 1], _impl->d->xmat[9 * tid + 2],
                _impl->d->xmat[9 * tid + 3], _impl->d->xmat[9 * tid + 4], _impl->d->xmat[9 * tid + 5],
                _impl->d->xmat[9 * tid + 6], _impl->d->xmat[9 * tid + 7], _impl->d->xmat[9 * tid + 8]
            );

            const cv::Vec3d p_obj = p_body + R_wo * _impl->canon_offset;
            out_R = R_wc.t() * R_wo;
            out_t = R_wc.t() * (p_obj - p_cam);
            return;
        }
    }
#endif
    out_R = _impl->target_R;
    out_t = _impl->target_t;
}

bool MuJoCoSimSource::grabFrame(RgbdFrame& out_frame) {
#ifdef Z2C_HAS_MUJOCO
    if (!_impl->opened && !open()) return false;
    _impl->makeCurrent();

    const int w = _impl->width;
    const int h = _impl->height;
    const mjrRect vp = {0, 0, w, h};

    mjv_updateScene(_impl->m, _impl->d, &_impl->opt, nullptr, &_impl->cam, mjCAT_ALL, &_impl->scn);
    mjr_render(vp, &_impl->scn, &_impl->con);
    mjr_readPixels(_impl->rgb_buf.data(), _impl->depth_buf.data(), vp, &_impl->con);

    cv::Mat raw_rgb(h, w, CV_8UC3, _impl->rgb_buf.data());
    cv::Mat flip_rgb;
    cv::flip(raw_rgb, flip_rgb, 0);
    cv::cvtColor(flip_rgb, out_frame.rgb, cv::COLOR_RGB2BGR);

    cv::Mat raw_d(h, w, CV_32FC1, _impl->depth_buf.data());
    cv::Mat flip_d;
    cv::flip(raw_d, flip_d, 0);

    out_frame.depth_z16.create(h, w, CV_16UC1);
    uint16_t* dst = out_frame.depth_z16.ptr<uint16_t>(0);
    const float* src = flip_d.ptr<float>(0);

    const float extent = static_cast<float>(_impl->m->stat.extent);
    const float z_near = static_cast<float>(_impl->m->vis.map.znear) * extent;
    const float z_far  = static_cast<float>(_impl->m->vis.map.zfar) * extent;
    const int total = w * h;

    for (int i = 0; i < total; ++i) {
        const float zn = src[i];
        if (zn >= 0.9999f || zn <= 0.0f) {
            dst[i] = 0;
        } else {
            const float zm = (z_near * z_far) / (z_far - zn * (z_far - z_near));
            dst[i] = (zm >= 0.12f && zm <= 3.5f)
                         ? static_cast<uint16_t>(std::clamp(zm * 1000.0f + 0.5f, 0.0f, 65535.0f))
                         : 0;
        }
    }

    out_frame.width = static_cast<uint32_t>(w);
    out_frame.height = static_cast<uint32_t>(h);
    out_frame.intrinsics = _impl->intr;
    out_frame.depth_scale = 0.001;
    out_frame.color_stride_bytes = static_cast<uint32_t>(out_frame.rgb.step[0]);
    out_frame.depth_stride_bytes = static_cast<uint32_t>(out_frame.depth_z16.step[0]);
    out_frame.rgb_timestamp_ms = static_cast<double>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    out_frame.depth_timestamp_ms = out_frame.rgb_timestamp_ms;
    return true;
#else
    (void)out_frame;
    return false;
#endif
}

} // namespace z2c
