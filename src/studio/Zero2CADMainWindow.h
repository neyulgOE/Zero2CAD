#pragma once

#include "UnifiedViewport3D.h"
#include "z2c/cad/CADHierarchyBuilder.h"
#include "z2c/engine/SceneGraphManager.h"
#include "z2c/hal/ISensorSource.h"

#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMainWindow>
#include <QMouseEvent>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QRubberBand>
#include <QSplitter>
#include <QStackedWidget>
#include <QTimer>
#include <memory>

namespace z2c {

// Interactive RGB Video Canvas supporting BOTH 1-Click Point AND Drag-Box ROI selection!
class InteractiveVideoWidget : public QLabel {
    Q_OBJECT
public:
    explicit InteractiveVideoWidget(QWidget* parent = nullptr);
    void setFrameSize(int w, int h) { _frame_w = w; _frame_h = h; }
    void setSelectionEnabled(bool en);

signals:
    void pointClicked(int u, int v);
    void boxSelected(const QRect& img_rect);

protected:
    void mousePressEvent(QMouseEvent* e) override;
    void mouseMoveEvent(QMouseEvent* e) override;
    void mouseReleaseEvent(QMouseEvent* e) override;

private:
    bool mapWidgetToImage(const QPoint& wp, QPoint& out_ip) const;

    int _frame_w = 640;
    int _frame_h = 480;
    bool _selection_enabled = true;
    bool _dragging = false;
    QPoint _drag_start;
    QRubberBand* _rubber_band = nullptr;
};

class Zero2CADMainWindow : public QMainWindow {
    Q_OBJECT
public:
    enum WorkflowMode {
        ModeScanUnknown = 0, // ① Quét Vật Mới (Chưa có CAD)
        ModeEditAndPack = 1, // ② Sửa 3D & Tạo Model (.onnx)
        ModeRun6DoF     = 2  // ③ Nhận Diện 6DoF Tự Động
    };

    explicit Zero2CADMainWindow(QWidget* parent = nullptr);
    ~Zero2CADMainWindow() override;

protected:
    void keyPressEvent(QKeyEvent* e) override;

private slots:
    void switchWorkflowMode(int mode);
    void onQuickDemoClicked();
    void onSourceComboActivated(int index);
    void onBrowseExternalSourceClicked();
    void onPlayPauseClicked();
    void onRecordToggled();
    void onFrameTick();

    // Mode 1: Scan & Track Unknown Object
    void onVideoPointClicked(int u, int v);
    void onVideoBoxSelected(const QRect& img_rect);
    void onFinishScanToCadClicked();

    // Mode 2: CAD Edit & 1-Click ONNX Builder
    void onCadListClicked(QListWidgetItem* item);
    void onOpenExternalMeshClicked();
    void onSavePlyClicked();
    void onSaveObjClicked();
    void onCleanAndSharpenCadClicked();
    void onOneClickBuildOnnxClicked();

    // Mode 3: 1-Click 6DoF Production
    void onOnnxModelListClicked(QListWidgetItem* item);
    void onBrowseExternalOnnxClicked();

private:
    void setupUi();
    void populateDiscoveredSources();
    void populateDiscoveredCadFiles();
    void populateDiscoveredOnnxModels(const QString& select_path = QString());
    bool openSourceSpec(const QString& spec);
    bool loadOnnxModelByPath(const QString& path);
    void renderCurrentFrameToViews();
    void updateStatusPillsAndPoseReadout(const std::vector<ObjectPose>& poses);
    void appendLog(const QString& msg);
    QString resolveProjectRoot() const;
    QString resolvePythonBin() const;

    WorkflowMode _mode = ModeRun6DoF;
    std::unique_ptr<ISensorSource> _sensor;
    AsyncRingRecorder _recorder;
    SceneGraphManager _scene_mgr;
    RgbdFrame _latest_frame;
    std::vector<ObjectPose> _latest_poses;
    QTimer* _stream_timer = nullptr;
    bool _paused = false;
    int _tick_count = 0;

    // Top Navigation & Media Bar
    QButtonGroup* _mode_btn_group = nullptr;
    QPushButton* _btn_mode_scan = nullptr;
    QPushButton* _btn_mode_edit = nullptr;
    QPushButton* _btn_mode_run  = nullptr;
    QComboBox*   _combo_sources = nullptr;
    QPushButton* _btn_play_pause = nullptr;
    QPushButton* _btn_record = nullptr;

    // Context Banner + Adaptive Center Stage
    QLabel* _banner_guide = nullptr;
    QSplitter* _center_splitter = nullptr;
    QWidget* _video_panel = nullptr;
    InteractiveVideoWidget* _video_view = nullptr;
    QLabel* _depth_view = nullptr;
    QWidget* _mesh_panel = nullptr;
    UnifiedViewport3D* _viewport_3d = nullptr;
    QCheckBox* _chk_heatmap = nullptr;

    // Right Contextual Stack (3 Pages matching the 3 Modes)
    QStackedWidget* _side_stack = nullptr;

    // Page 1: Scan Unknown
    QLineEdit* _edit_scan_name = nullptr;
    QProgressBar* _bar_scan_cov = nullptr;
    QLabel* _lbl_scan_hint = nullptr;

    // Page 2: CAD Edit & 1-Click ONNX
    QListWidget* _list_cad_files = nullptr;
    QPushButton* _btn_eraser = nullptr;
    QPushButton* _btn_sharpen_cad = nullptr;
    QPushButton* _btn_build_onnx = nullptr;
    QProgressBar* _bar_onnx_build = nullptr;
    QString _current_mesh_path;

    // Page 3: Run 6DoF
    QListWidget* _list_onnx_models = nullptr;
    QLabel* _pill_depth = nullptr;
    QLabel* _pill_state = nullptr;
    QLabel* _pill_speed = nullptr;
    QLabel* _lbl_pose_xyz = nullptr;
    QLabel* _lbl_pose_rpy = nullptr;
    QCheckBox* _chk_multi_obj = nullptr;
    QCheckBox* _chk_smooth_track = nullptr;
    QCheckBox* _chk_show_depth_map = nullptr;

    // Collapsible Footer Log
    QPushButton* _btn_toggle_log = nullptr;
    QLabel* _lbl_footer_status = nullptr;
    QPlainTextEdit* _log_console = nullptr;
};

} // namespace z2c
