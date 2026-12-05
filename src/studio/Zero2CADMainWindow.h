#pragma once

#include "UnifiedViewport3D.h"
#include "z2c/cad/CADHierarchyBuilder.h"
#include "z2c/engine/SceneGraphManager.h"
#include "z2c/hal/ISensorSource.h"

#include <QCheckBox>
#include <QComboBox>
#include <QLabel>
#include <QLineEdit>
#include <QMainWindow>
#include <QMouseEvent>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QTabWidget>
#include <QTimer>
#include <memory>

namespace z2c {

// Clickable RGB HUD widget allowing Point2Pose 1-Click unknown object initialization directly on live video!
class InteractiveVideoWidget : public QLabel {
    Q_OBJECT
public:
    explicit InteractiveVideoWidget(QWidget* parent = nullptr);
    void setFrameSize(int w, int h) { _frame_w = w; _frame_h = h; }

signals:
    void videoClicked(int u, int v);

protected:
    void mousePressEvent(QMouseEvent* e) override;

private:
    int _frame_w = 640;
    int _frame_h = 480;
};

class Zero2CADMainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit Zero2CADMainWindow(QWidget* parent = nullptr);
    ~Zero2CADMainWindow() override;

private slots:
    void onConnectSourceClicked();
    void onDisconnectSourceClicked();
    void onFrameTick();
    void onVideoClicked(int u, int v);
    void onRecordToggled();
    void onCrystallizeClicked();
    void onPostProcessCadClicked();
    void onCompileHierarchyClicked();
    void onLoadOnnxClicked();
    void onOpenMeshFileClicked();
    void onSavePlyClicked();
    void onSaveObjClicked();

private:
    void setupUi();
    void appendLog(const QString& msg);
    QString resolveProjectRoot() const;
    QString resolvePythonBin() const;

    std::unique_ptr<ISensorSource> _sensor;
    AsyncRingRecorder _recorder;
    SceneGraphManager _scene_mgr;
    RgbdFrame _latest_frame;
    QTimer* _stream_timer = nullptr;
    int _ui_tick_counter = 0;

    // UI Header & Center Views
    QLabel* _status_badge = nullptr;
    InteractiveVideoWidget* _video_view = nullptr;
    UnifiedViewport3D* _viewport_3d = nullptr;
    QPushButton* _btn_mode_cloud = nullptr;
    QPushButton* _btn_mode_mesh = nullptr;
    QCheckBox* _chk_coverage_heatmap = nullptr;

    // Sidebar Tabs
    QTabWidget* _mode_tabs = nullptr;

    // Tab 1: Zero-Prior Track & Live Scan (Point2Pose Mode)
    QComboBox* _combo_source = nullptr;
    QPushButton* _btn_connect = nullptr;
    QPushButton* _btn_disconnect = nullptr;
    QPushButton* _btn_record = nullptr;
    QLineEdit* _edit_obj_label = nullptr;
    QCheckBox* _chk_live_tsdf = nullptr;
    QProgressBar* _bar_coverage = nullptr;
    QPushButton* _btn_clear_free = nullptr;
    QPushButton* _btn_crystallize = nullptr;

    // Tab 2: CAD Post-Process & Hierarchy Compiler
    QPushButton* _btn_auto_clean = nullptr;
    QPushButton* _btn_eraser = nullptr;
    QPushButton* _btn_undo = nullptr;
    QPushButton* _btn_postprocess_py = nullptr;
    QPushButton* _btn_build_hierarchy = nullptr;
    QString _current_mesh_path;

    // Tab 3: Production 6DoF Metrology
    QLabel* _lbl_loaded_onnx = nullptr;
    QCheckBox* _chk_run_cad = nullptr;
    QCheckBox* _chk_multi_inst = nullptr;
    QCheckBox* _chk_temporal = nullptr;
    QLabel* _lbl_telemetry = nullptr;

    // Log Console
    QPlainTextEdit* _log_console = nullptr;
};

} // namespace z2c
