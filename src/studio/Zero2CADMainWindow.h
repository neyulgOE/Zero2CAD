#pragma once

#include "SmartVideoCanvas.h"
#include "StudioDialogs.h"
#include "UnifiedViewport3D.h"
#include "z2c/cad/CADHierarchyBuilder.h"
#include "z2c/engine/SceneGraphManager.h"
#include "z2c/hal/ISensorSource.h"
#include "z2c/hal/MuJoCoSimSource.h"

#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMainWindow>
#include <QPlainTextEdit>
#include <QProcess>
#include <QProgressBar>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QSplitter>
#include <QStackedWidget>
#include <QTabWidget>
#include <QTimer>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>

namespace z2c {

class Zero2CADMainWindow : public QMainWindow {
    Q_OBJECT
public:
    enum WorkspaceMode {
        ModeScan3D     = 0, // ① Quét & Dựng 3D (Live Point2Pose TSDF + Offline GLOMAP/Turntable + 6-step CAD Postprocess)
        ModeCadTrain   = 1, // ② Chuẩn Bị & Train AI (Hierarchy + Symmetry + Real GPU Training + ONNX + RKNN)
        ModeRun6DoF    = 2, // ③ Nhận Diện 6DoF (Live Async + .bag Stepper + Static RGB-D + MuJoCo Virtual 3D)
        ModePoint2Pose = 3  // ④ Bám Vật Lạ (Model-Free 6DoF + Hybrid Scene Graph)
    };

    enum class SourceKind {
        None = 0,
        LiveRealSense = 1,
        BagOrDataset  = 2,
        MuJoCoSim     = 3,
        StaticRgbd    = 4
    };

    explicit Zero2CADMainWindow(QWidget* parent = nullptr);
    ~Zero2CADMainWindow() override;

protected:
    void keyPressEvent(QKeyEvent* e) override;

private slots:
    void switchWorkspace(int mode_id);
    void onQuickDemoClicked();
    void onSourceComboActivated(int index);
    void onPlayPauseClicked();
    void onRecordToggled();
    void onSnapshotClicked();
    void onStreamTick();

    // Bag / Dataset Frame-by-Frame Stepper
    void onBagRestartClicked();
    void onBagToggleAutoClicked();
    void onBagStepNextClicked();

    // MuJoCo Live Sliders
    void onMuJoCoOrbitSliderChanged();

    // Canvas Interactions (Point2Pose Click/Box & 2D ROI Crop)
    void onCanvasPointClicked(int u, int v);
    void onCanvasBoxSelected(const QRect& img_rect);
    void onCanvasRoiChanged(bool active);

    // Workspace ①: Scan & Offline Reconstruction & 6-Step Postprocess
    void onFinishLiveScanClicked();
    void onRunOfflineReconstructClicked();
    void onRunCadPostprocessClicked();

    // Workspace ②: CAD Prep, Real GPU Training, Verification & RKNN
    void onCadListClicked(QListWidgetItem* item);
    void onOpenExternalMeshClicked();
    void onToggleRegionColorsClicked(bool checked);
    void onOpenOrientationSymmetryDialog();
    void onStartOrCancelTrainingClicked();
    void onClearCadCacheClicked();
    void onRunMathBenchmarksClicked();
    void onOpenRknnDialogClicked();

    // Workspace ③ & ④: Model Hot-Swap & Hybrid Point2Pose
    void onOnnxModelListClicked(QListWidgetItem* item);
    void onBrowseExternalOnnxClicked();
    void onExportActiveUnknownToCadClicked();

private:
    void setupUi();
    QWidget* buildWorkspaceScanPage();
    QWidget* buildWorkspaceTrainPage();
    QWidget* buildWorkspaceRun6DoFPage();
    QWidget* buildWorkspacePoint2PosePage();

    void populateSourcesCombo();
    void populateOfflineRecordsCombo();
    void populateCadFilesList();
    void populateOnnxModelsList(const QString& select_path = QString());

    bool openSourceSpec(const QString& spec);
    bool openStaticRgbdDialog();
    bool startMuJoCoVirtualSim();
    QString findMatchingCadMeshForActiveModel() const;
    bool loadOnnxModelByPath(const QString& path);

    // Async Latest-Frame Worker + Synchronous Stepper Execution
    void startInferWorker();
    void stopInferWorker();
    void submitAsyncInference(const RgbdFrame& frame);
    void runSynchronousInferenceOnCurrentFrame(bool single_shot = false);

    void refreshDisplayViews();
    void updateTelemetryReadouts(const std::vector<ObjectPose>& poses, double latency_ms);
    void appendLog(const QString& msg);
    QString resolveProjectRoot() const;
    QString resolvePythonBin() const;

    WorkspaceMode _mode = ModeRun6DoF;
    SourceKind _source_kind = SourceKind::None;
    std::unique_ptr<ISensorSource> _sensor;
    MuJoCoSimSource* _mujoco_ptr = nullptr; // Non-owning convenience pointer when _source_kind == MuJoCoSim
    AsyncRingRecorder _recorder;
    SceneGraphManager _scene_mgr;

    RgbdFrame _latest_frame;
    std::vector<ObjectPose> _latest_poses;
    double _latest_latency_ms = 0.0;
    bool _latest_has_gt = false;
    cv::Matx33d _latest_gt_R = cv::Matx33d::eye();
    cv::Vec3d _latest_gt_t{0, 0, 0};

    QTimer* _stream_timer = nullptr;
    bool _paused = false;
    int _tick_count = 0;

    // Bag / Dataset Stepper State
    bool _bag_auto_play = false;
    int _bag_frame_idx = 0;
    double _bag_lat_sum = 0.0;
    double _bag_lat_min = 9999.0;
    double _bag_lat_max = 0.0;
    int _bag_lat_cnt = 0;

    // Async Latest-Frame Worker Thread
    std::thread _infer_thread;
    std::mutex _infer_mtx;
    std::condition_variable _infer_cv;
    bool _infer_stop = false;
    bool _infer_has_job = false;
    std::atomic<bool> _infer_busy{false};
    RgbdFrame _infer_job_frame;
    cv::Rect _infer_job_roi;
    bool _infer_job_run_cad = true;

    // Active Background Python Subprocesses
    QProcess* _offline_recon_proc = nullptr;
    QProcess* _train_proc = nullptr;

    // ─── Top Navigation & Media Header ──────────────────────────────────────
    QButtonGroup* _ws_btn_group = nullptr;
    QComboBox* _combo_sources = nullptr;
    QPushButton* _btn_play_pause = nullptr;
    QPushButton* _btn_record = nullptr;
    QPushButton* _btn_snapshot = nullptr;

    // ─── Center Stage (Pill Bar + Video Canvas + Depth + 3D Viewport) ───────
    QWidget* _video_pill_bar = nullptr;
    QCheckBox* _pill_obb = nullptr;
    QCheckBox* _pill_wire = nullptr;
    QCheckBox* _pill_axes = nullptr;
    QCheckBox* _pill_pts = nullptr;
    QCheckBox* _pill_depth = nullptr;
    QCheckBox* _pill_3d_fov = nullptr;
    QPushButton* _btn_clear_roi = nullptr;

    QSplitter* _center_splitter = nullptr;
    QWidget* _video_stage = nullptr;
    SmartVideoCanvas* _video_canvas = nullptr;
    QLabel* _depth_label = nullptr;

    QWidget* _viewport_stage = nullptr;
    UnifiedViewport3D* _viewport_3d = nullptr;
    QPushButton* _btn_vp_eraser = nullptr;
    QCheckBox* _chk_vp_heatmap = nullptr;

    // ─── Right Contextual Stack (4 Clean Pages) ─────────────────────────────
    QStackedWidget* _right_stack = nullptr;

    // Page ①: Scan & Reconstruct & 6-Step Postprocess
    QTabWidget* _scan_tabs = nullptr;
    QLineEdit* _edit_live_scan_name = nullptr;
    QProgressBar* _bar_live_cov = nullptr;
    QLabel* _lbl_live_scan_hint = nullptr;

    QComboBox* _combo_offline_records = nullptr;
    QComboBox* _combo_offline_mode = nullptr;
    QLineEdit* _edit_offline_prompt = nullptr;
    QCheckBox* _chk_offline_promptda = nullptr;
    QPushButton* _btn_offline_run = nullptr;
    QProgressBar* _bar_offline_prog = nullptr;

    QPushButton* _btn_postprocess_cad = nullptr;
    QCheckBox* _chk_pp_bilateral = nullptr;
    QCheckBox* _chk_pp_fill_holes = nullptr;
    QCheckBox* _chk_pp_cap_base = nullptr;
    QCheckBox* _chk_pp_solidify = nullptr;
    QCheckBox* _chk_pp_sharpen = nullptr;
    QCheckBox* _chk_pp_align_mm = nullptr;

    // Page ②: CAD Prep & Real GPU Training
    QListWidget* _list_cad = nullptr;
    QPushButton* _btn_region_colors = nullptr;
    QLineEdit* _edit_train_name = nullptr;
    QString _selected_symmetry = "preserve";
    QString _current_mesh_path;
    bool _scan_has_mesh = false;

    QPushButton* _btn_train_onnx = nullptr;
    QProgressBar* _bar_train = nullptr;
    QLabel* _lbl_train_metrics = nullptr;
    QSpinBox* _spin_epochs = nullptr;
    QSpinBox* _spin_samples_ep = nullptr;
    QSpinBox* _spin_batch = nullptr;
    QDoubleSpinBox* _spin_lr = nullptr;
    QCheckBox* _chk_skip_train = nullptr;

    // Page ③: 6DoF Recognition & Contextual Source Controls
    QListWidget* _list_onnx = nullptr;
    QCheckBox* _chk_multi_inst = nullptr;
    QCheckBox* _chk_temporal_smooth = nullptr;

    QStackedWidget* _source_ctrl_stack = nullptr;
    // Subpage 1: Bag Stepper
    QLabel* _lbl_bag_progress = nullptr;
    QSlider* _slider_bag = nullptr;
    QPushButton* _btn_bag_auto = nullptr;
    QLabel* _lbl_bag_latency = nullptr;
    // Subpage 2: MuJoCo Virtual Camera Sliders
    QSlider* _sl_mj_height = nullptr;
    QSlider* _sl_mj_dist = nullptr;
    QSlider* _sl_mj_azimuth = nullptr;
    QSlider* _sl_mj_panx = nullptr;
    QSlider* _sl_mj_yaw = nullptr;
    QSlider* _sl_mj_occ = nullptr;
    QLabel* _lbl_mj_gt_err = nullptr;
    // Subpage 3: Static RGB-D
    QLabel* _lbl_static_info = nullptr;

    // 6DoF Readout Card
    QLabel* _lbl_pose_summary = nullptr;
    QLabel* _lbl_pose_xyz_rpy = nullptr;
    QLabel* _lbl_pose_world = nullptr;

    // Page ④: Point2Pose Unknown & Hybrid Tracking
    QLineEdit* _edit_p2p_name = nullptr;
    QCheckBox* _chk_p2p_hybrid = nullptr;
    QListWidget* _list_p2p_entities = nullptr;

    // ─── Collapsible Footer Log ─────────────────────────────────────────────
    QPushButton* _btn_toggle_log = nullptr;
    QLabel* _lbl_footer = nullptr;
    QPlainTextEdit* _log_console = nullptr;
};

} // namespace z2c
