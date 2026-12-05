#include "Zero2CADMainWindow.h"

#include <QApplication>
#include <QDateTime>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QImage>
#include <QMessageBox>
#include <QPixmap>
#include <QProcess>
#include <QSplitter>
#include <QStandardPaths>
#include <QStatusBar>
#include <QVBoxLayout>
#include <opencv2/imgproc.hpp>

namespace z2c {

InteractiveVideoWidget::InteractiveVideoWidget(QWidget* parent) : QLabel(parent) {
    setAlignment(Qt::AlignCenter);
    setMinimumSize(420, 320);
    setCursor(Qt::CrossCursor);
    setStyleSheet("QLabel { background:#090b10; border:1px solid #1e293b; border-radius:6px; color:#64748b; }");
    setText("RGB-D Stream\n(Click chuột trái lên vật lạ để Track & Quét 3D 6DoF tức thì)");
}

void InteractiveVideoWidget::mousePressEvent(QMouseEvent* e) {
    if (e->button() == Qt::LeftButton && _frame_w > 0 && _frame_h > 0) {
        const QPixmap pm = pixmap(Qt::ReturnByValue);
        if (!pm.isNull()) {
            const QSize pm_sz = pm.size();
            const int ox = (width() - pm_sz.width()) / 2;
            const int oy = (height() - pm_sz.height()) / 2;
            const int lx = e->pos().x() - ox;
            const int ly = e->pos().y() - oy;
            if (lx >= 0 && lx < pm_sz.width() && ly >= 0 && ly < pm_sz.height()) {
                const int u = lx * _frame_w / std::max(1, pm_sz.width());
                const int v = ly * _frame_h / std::max(1, pm_sz.height());
                emit videoClicked(u, v);
                return;
            }
        }
    }
    QLabel::mousePressEvent(e);
}

Zero2CADMainWindow::Zero2CADMainWindow(QWidget* parent) : QMainWindow(parent) {
    setWindowTitle("Zero2CAD Studio — Unified 3D Scan • Point2Pose • Sub-2mm CAD 6DoF");
    resize(1460, 880);
    setupUi();

    _stream_timer = new QTimer(this);
    _stream_timer->setInterval(30); // ~33 FPS async UI driver
    connect(_stream_timer, &QTimer::timeout, this, &Zero2CADMainWindow::onFrameTick);
}

Zero2CADMainWindow::~Zero2CADMainWindow() {
    if (_recorder.isRecording()) _recorder.stop();
    if (_sensor) _sensor->close();
}

QString Zero2CADMainWindow::resolveProjectRoot() const {
    QDir d(QCoreApplication::applicationDirPath());
    while (!d.exists("python") && !d.isRoot()) d.cdUp();
    return d.absolutePath();
}

QString Zero2CADMainWindow::resolvePythonBin() const {
    const QDir root(resolveProjectRoot());
    for (const char* rel : {".venv_v2/bin/python3", "../TMVisionaryViewerApp/.venv_v2/bin/python3"}) {
        const QString p = root.absoluteFilePath(QString::fromUtf8(rel));
        if (QFile::exists(p)) return p;
    }
    return QStandardPaths::findExecutable("python3");
}

void Zero2CADMainWindow::setupUi() {
    setStyleSheet(R"(
        QMainWindow, QWidget { background-color:#0b0e14; color:#e2e8f0; font-family:'Inter','Segoe UI',sans-serif; font-size:12px; }
        QGroupBox { background:#131722; border:1px solid #1e293b; border-radius:7px; margin-top:12px; padding:12px 8px 8px 8px; font-weight:bold; color:#60a5fa; }
        QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 6px; background:#0b0e14; }
        QPushButton { background:#1e293b; color:#f8fafc; border:1px solid #334155; border-radius:5px; padding:5px 10px; font-weight:600; min-height:26px; }
        QPushButton:hover { background:#2d3d54; border-color:#60a5fa; }
        QPushButton:disabled { background:#141720; color:#475569; }
        QComboBox, QLineEdit { background:#0f172a; color:#f8fafc; border:1px solid #334155; border-radius:5px; padding:4px 8px; min-height:26px; }
        QTabWidget::pane { border:1px solid #1e293b; background:#111520; border-radius:6px; }
        QTabBar::tab { background:#161b26; color:#94a3b8; padding:7px 12px; border-top-left-radius:5px; border-top-right-radius:5px; font-weight:bold; }
        QTabBar::tab:selected { background:#1d4ed8; color:white; }
        QProgressBar { border:1px solid #334155; border-radius:4px; background:#0f172a; text-align:center; height:18px; }
        QProgressBar::chunk { background:#10b981; border-radius:3px; }
        QPlainTextEdit { background:#090b10; color:#94a3b8; border:1px solid #1e293b; border-radius:5px; font-family:'JetBrains Mono','Consolas',monospace; font-size:11px; }
    )");

    auto* central = new QWidget(this);
    auto* root_vl = new QVBoxLayout(central);
    root_vl->setContentsMargins(6, 5, 6, 5);
    root_vl->setSpacing(6);

    // ── Header Bar ──────────────────────────────────────────────────────────
    auto* header = new QFrame;
    header->setFixedHeight(38);
    header->setStyleSheet("QFrame { background:#131722; border:1px solid #1e293b; border-radius:6px; }");
    auto* h_hl = new QHBoxLayout(header);
    h_hl->setContentsMargins(12, 0, 12, 0);
    auto* title = new QLabel("◆ Zero2CAD Studio");
    title->setStyleSheet("font-size:14px; font-weight:800; color:#38bdf8; border:none;");
    auto* sub = new QLabel("Point2Pose Model-Free  •  Live 6-Face TSDF  •  Sub-2mm CAD 6DoF");
    sub->setStyleSheet("color:#94a3b8; font-size:11px; border:none;");
    _status_badge = new QLabel("● Idle");
    _status_badge->setStyleSheet("color:#ef4444; font-weight:bold; border:none;");

    h_hl->addWidget(title);
    h_hl->addSpacing(8);
    h_hl->addWidget(sub);
    h_hl->addStretch(1);
    h_hl->addWidget(_status_badge);
    root_vl->addWidget(header);

    // ── Main Splitter (Left Dual Views | Right 3-Mode Workflow) ─────────────
    auto* vert_split = new QSplitter(Qt::Vertical);
    auto* main_split = new QSplitter(Qt::Horizontal);

    // Left: RGB-D Interactive Video + 3D OpenGL Unified Viewport
    auto* views_container = new QWidget;
    auto* views_vl = new QVBoxLayout(views_container);
    views_vl->setContentsMargins(0, 0, 0, 0);
    views_vl->setSpacing(5);

    auto* bar_hl = new QHBoxLayout;
    _btn_mode_cloud = new QPushButton("📡 Live Cloud");
    _btn_mode_mesh = new QPushButton("🧱 Mesh 3D / CAD");
    _chk_coverage_heatmap = new QCheckBox("Bản đồ nhiệt độ phủ 6 mặt");
    _chk_coverage_heatmap->setChecked(true);
    auto* btn_iso = new QPushButton("Iso");
    auto* btn_center = new QPushButton("Center (C)");
    auto* chk_wire = new QCheckBox("Wireframe");

    connect(_btn_mode_cloud, &QPushButton::clicked, this, [this] { _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::LivePointCloud); });
    connect(_btn_mode_mesh, &QPushButton::clicked, this, [this] { _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D); });
    connect(btn_iso, &QPushButton::clicked, this, [this] { _viewport_3d->setViewPreset(4); });
    connect(btn_center, &QPushButton::clicked, this, [this] { _viewport_3d->autoCenter(); });
    connect(chk_wire, &QCheckBox::toggled, _viewport_3d, &UnifiedViewport3D::setWireframeMode);

    bar_hl->addWidget(_btn_mode_cloud);
    bar_hl->addWidget(_btn_mode_mesh);
    bar_hl->addWidget(btn_iso);
    bar_hl->addWidget(btn_center);
    bar_hl->addWidget(chk_wire);
    bar_hl->addWidget(_chk_coverage_heatmap);
    bar_hl->addStretch(1);
    views_vl->addLayout(bar_hl);

    auto* dual_view_split = new QSplitter(Qt::Horizontal);
    _video_view = new InteractiveVideoWidget;
    _viewport_3d = new UnifiedViewport3D;
    connect(_video_view, &InteractiveVideoWidget::videoClicked, this, &Zero2CADMainWindow::onVideoClicked);
    connect(chk_wire, &QCheckBox::toggled, _viewport_3d, &UnifiedViewport3D::setWireframeMode);
    connect(_viewport_3d, &UnifiedViewport3D::statusMessage, this, &Zero2CADMainWindow::appendLog);

    dual_view_split->addWidget(_video_view);
    dual_view_split->addWidget(_viewport_3d);
    dual_view_split->setSizes({520, 560});
    views_vl->addWidget(dual_view_split, 1);
    main_split->addWidget(views_container);

    // Right: Source Control + 3-Tab Unified Sidebar
    auto* right_panel = new QWidget;
    right_panel->setMinimumWidth(365);
    right_panel->setMaximumWidth(430);
    auto* r_vl = new QVBoxLayout(right_panel);
    r_vl->setContentsMargins(4, 0, 4, 0);

    auto* src_box = new QGroupBox("Nguồn Cảm Biến RGB-D");
    auto* src_vl = new QVBoxLayout(src_box);
    auto* src_row = new QHBoxLayout;
    _combo_source = new QComboBox;
    _combo_source->addItem("Intel RealSense D435/D435if (Live)", 0);
    _combo_source->addItem("Mở File .bag (RealSense Replay)", 1);
    _combo_source->addItem("Mở Thư Mục Dataset (rgb + depth_raw)", 2);
    _btn_connect = new QPushButton("⚡ Mở");
    _btn_connect->setStyleSheet("QPushButton { background:#1d4ed8; }");
    _btn_disconnect = new QPushButton("Ngắt");
    _btn_disconnect->setEnabled(false);
    src_row->addWidget(_combo_source, 1);
    src_row->addWidget(_btn_connect);
    src_row->addWidget(_btn_disconnect);
    src_vl->addLayout(src_row);

    _btn_record = new QPushButton("🔴 Ghi Dataset (RGB-D + IMU RingBuffer)");
    _btn_record->setEnabled(false);
    src_vl->addWidget(_btn_record);
    r_vl->addWidget(src_box);

    connect(_btn_connect, &QPushButton::clicked, this, &Zero2CADMainWindow::onConnectSourceClicked);
    connect(_btn_disconnect, &QPushButton::clicked, this, &Zero2CADMainWindow::onDisconnectSourceClicked);
    connect(_btn_record, &QPushButton::clicked, this, &Zero2CADMainWindow::onRecordToggled);

    _mode_tabs = new QTabWidget;

    // ── TAB 1: Model-Free Track & Live Scan (Point2Pose) ────────────────────
    auto* tab1 = new QWidget;
    auto* t1_vl = new QVBoxLayout(tab1);
    auto* lbl_hint = new QLabel("Click chuột trái trực tiếp lên vật bất kỳ trên khung video RGB để bám 6DoF tức thì & bồi đắp lưới 3D 6 mặt (không cần CAD).");
    lbl_hint->setWordWrap(true);
    lbl_hint->setStyleSheet("color:#93c5fd; padding:4px;");
    t1_vl->addWidget(lbl_hint);

    _edit_obj_label = new QLineEdit("new_part");
    _edit_obj_label->setPlaceholderText("Tên định danh vật mới...");
    _chk_live_tsdf = new QCheckBox("Bật dựng lưới TSDF 6 mặt thời gian thực (16.8 MB RAM)");
    _chk_live_tsdf->setChecked(true);
    _bar_coverage = new QProgressBar;
    _bar_coverage->setRange(0, 100);
    _bar_coverage->setValue(0);
    _bar_coverage->setFormat("Độ phủ góc nhìn 8 phần tám: %p%");

    _btn_crystallize = new QPushButton("💎 Kết Tinh Thành Chuẩn CAD (Crystallize)");
    _btn_crystallize->setStyleSheet("QPushButton { background:#059669; border-color:#10b981; min-height:32px; }");
    _btn_clear_free = new QPushButton("🗑 Xóa các Slot Vật Lạ đang Track");

    t1_vl->addWidget(new QLabel("Tên vật thể:"));
    t1_vl->addWidget(_edit_obj_label);
    t1_vl->addWidget(_chk_live_tsdf);
    t1_vl->addWidget(_bar_coverage);
    t1_vl->addWidget(_btn_crystallize);
    t1_vl->addWidget(_btn_clear_free);
    t1_vl->addStretch(1);

    connect(_btn_crystallize, &QPushButton::clicked, this, &Zero2CADMainWindow::onCrystallizeClicked);
    connect(_btn_clear_free, &QPushButton::clicked, this, [this] {
        _scene_mgr.clearModelFreeObjects();
        _bar_coverage->setValue(0);
        appendLog("Đã xóa tất cả các vật thể Model-Free.");
    });

    // ── TAB 2: CAD Cleanup & Compiler ───────────────────────────────────────
    auto* tab2 = new QWidget;
    auto* t2_vl = new QVBoxLayout(tab2);
    auto* clean_row = new QHBoxLayout;
    _btn_auto_clean = new QPushButton("🧹 Lọc Rời");
    _btn_eraser = new QPushButton("✂ Tẩy Vùng");
    _btn_eraser->setCheckable(true);
    _btn_undo = new QPushButton("↩ Undo");
    clean_row->addWidget(_btn_auto_clean);
    clean_row->addWidget(_btn_eraser);
    clean_row->addWidget(_btn_undo);
    t2_vl->addLayout(clean_row);

    auto* io_row = new QHBoxLayout;
    auto* btn_open_mesh = new QPushButton("📂 Mở STL/PLY/OBJ");
    auto* btn_save_ply = new QPushButton("💾 Lưu PLY");
    auto* btn_save_obj = new QPushButton("📤 Xuất OBJ");
    io_row->addWidget(btn_open_mesh);
    io_row->addWidget(btn_save_ply);
    io_row->addWidget(btn_save_obj);
    t2_vl->addLayout(io_row);

    _btn_postprocess_py = new QPushButton("✨ Làm Sắc Mặt Phẳng/Trụ & Chuẩn Hóa (crystallize_cad.py)");
    _btn_postprocess_py->setStyleSheet("QPushButton { background:#0f766e; min-height:30px; }");
    _btn_build_hierarchy = new QPushButton("⚙ Biên Dịch Canonical CAD Hierarchy 4 Tầng (C++)");
    _btn_build_hierarchy->setStyleSheet("QPushButton { background:#4f46e5; min-height:30px; }");

    t2_vl->addWidget(_btn_postprocess_py);
    t2_vl->addWidget(_btn_build_hierarchy);
    t2_vl->addStretch(1);

    connect(_btn_auto_clean, &QPushButton::clicked, _viewport_3d, &UnifiedViewport3D::autoCleanLargestComponent);
    connect(_btn_eraser, &QPushButton::toggled, _viewport_3d, &UnifiedViewport3D::setEraserMode);
    connect(_btn_undo, &QPushButton::clicked, _viewport_3d, &UnifiedViewport3D::undo);
    connect(btn_open_mesh, &QPushButton::clicked, this, &Zero2CADMainWindow::onOpenMeshFileClicked);
    connect(btn_save_ply, &QPushButton::clicked, this, &Zero2CADMainWindow::onSavePlyClicked);
    connect(btn_save_obj, &QPushButton::clicked, this, &Zero2CADMainWindow::onSaveObjClicked);
    connect(_btn_postprocess_py, &QPushButton::clicked, this, &Zero2CADMainWindow::onPostProcessCadClicked);
    connect(_btn_build_hierarchy, &QPushButton::clicked, this, &Zero2CADMainWindow::onCompileHierarchyClicked);

    // ── TAB 3: Production 6DoF Metrology ────────────────────────────────────
    auto* tab3 = new QWidget;
    auto* t3_vl = new QVBoxLayout(tab3);
    auto* btn_load_onnx = new QPushButton("📦 Nạp Gói Mô Hình Tự Chứa (.onnx)");
    btn_load_onnx->setStyleSheet("QPushButton { background:#1d4ed8; min-height:32px; }");
    _lbl_loaded_onnx = new QLabel("Chưa nạp model .onnx");
    _lbl_loaded_onnx->setWordWrap(true);
    _lbl_loaded_onnx->setStyleSheet("color:#cbd5e1; padding:4px;");

    _chk_run_cad = new QCheckBox("Kích hoạt nhánh CAD 6DoF Zero-Click");
    _chk_run_cad->setChecked(true);
    _chk_multi_inst = new QCheckBox("Đa cá thể (Multi-Instance Bin-Picking)");
    _chk_multi_inst->setChecked(true);
    _chk_temporal = new QCheckBox("Hybrid Temporal Tracker (< 12 ms CPU)");
    _chk_temporal->setChecked(true);
    _lbl_telemetry = new QLabel("Telemetry: Chờ dữ liệu...");
    _lbl_telemetry->setWordWrap(true);
    _lbl_telemetry->setStyleSheet("background:#090b10; border:1px solid #1e293b; border-radius:5px; padding:8px; font-family:monospace;");

    t3_vl->addWidget(btn_load_onnx);
    t3_vl->addWidget(_lbl_loaded_onnx);
    t3_vl->addWidget(_chk_run_cad);
    t3_vl->addWidget(_chk_multi_inst);
    t3_vl->addWidget(_chk_temporal);
    t3_vl->addWidget(_lbl_telemetry);
    t3_vl->addStretch(1);

    connect(btn_load_onnx, &QPushButton::clicked, this, &Zero2CADMainWindow::onLoadOnnxClicked);
    connect(_chk_multi_inst, &QCheckBox::toggled, this, [this](bool on) {
        _scene_mgr.cadEstimator().setMultiInstanceMode(on, 4);
    });
    connect(_chk_temporal, &QCheckBox::toggled, this, [this](bool on) {
        _scene_mgr.cadEstimator().setTemporalTrackingEnabled(on);
    });

    _mode_tabs->addTab(tab1, "1. Track & Quét");
    _mode_tabs->addTab(tab2, "2. Chuẩn Hóa CAD");
    _mode_tabs->addTab(tab3, "3. 6DoF Sản Xuất");
    r_vl->addWidget(_mode_tabs, 1);

    main_split->addWidget(right_panel);
    main_split->setStretchFactor(0, 1);
    main_split->setStretchFactor(1, 0);

    _log_console = new QPlainTextEdit;
    _log_console->setReadOnly(true);
    _log_console->setMaximumBlockCount(400);
    _log_console->setFixedHeight(125);

    vert_split->addWidget(main_split);
    vert_split->addWidget(_log_console);
    root_vl->addWidget(vert_split, 1);
    setCentralWidget(central);

    appendLog("Zero2CAD Studio sẵn sàng — Hợp nhất Point2Pose + 3D Reconstruction + Sub-2mm CAD 6DoF.");
}

void Zero2CADMainWindow::appendLog(const QString& msg) {
    const QString ts = QDateTime::currentDateTime().toString("HH:mm:ss");
    _log_console->appendPlainText(QString("[%1] %2").arg(ts, msg));
}

void Zero2CADMainWindow::onConnectSourceClicked() {
    if (_sensor) _sensor->close();
    const int mode = _combo_source->currentData().toInt();
    if (mode == 0) {
        _sensor = std::make_unique<RealSenseLiveSource>(640, 480, 30, true);
    } else if (mode == 1) {
        const QString bag = QFileDialog::getOpenFileName(this, "Chọn file RealSense .bag", resolveProjectRoot(), "ROS Bag (*.bag)");
        if (bag.isEmpty()) return;
        _sensor = std::make_unique<RealSenseBagSource>(bag.toStdString(), false);
    } else {
        const QString dir = QFileDialog::getExistingDirectory(this, "Chọn thư mục Dataset (rgb + depth_raw)", resolveProjectRoot());
        if (dir.isEmpty()) return;
        _sensor = std::make_unique<FolderDatasetSource>(dir.toStdString(), true);
    }

    if (!_sensor->open()) {
        QMessageBox::warning(this, "Không thể mở nguồn RGB-D", "Kiểm tra kết nối cảm biến hoặc đường dẫn dữ liệu.");
        _sensor.reset();
        return;
    }

    _btn_connect->setEnabled(false);
    _btn_disconnect->setEnabled(true);
    _btn_record->setEnabled(true);
    _status_badge->setText("● Streaming: " + QString::fromStdString(_sensor->deviceName()));
    _status_badge->setStyleSheet("color:#22c55e; font-weight:bold; border:none;");
    appendLog("Đã kết nối: " + QString::fromStdString(_sensor->deviceName()));
    _stream_timer->start();
}

void Zero2CADMainWindow::onDisconnectSourceClicked() {
    _stream_timer->stop();
    if (_recorder.isRecording()) onRecordToggled();
    if (_sensor) {
        _sensor->close();
        _sensor.reset();
    }
    _btn_connect->setEnabled(true);
    _btn_disconnect->setEnabled(false);
    _btn_record->setEnabled(false);
    _status_badge->setText("● Disconnected");
    _status_badge->setStyleSheet("color:#ef4444; font-weight:bold; border:none;");
    appendLog("Đã ngắt nguồn RGB-D.");
}

void Zero2CADMainWindow::onRecordToggled() {
    if (_recorder.isRecording()) {
        const int saved = _recorder.stop();
        _btn_record->setText("🔴 Ghi Dataset (RGB-D + IMU RingBuffer)");
        appendLog(QString("⏹ Đã lưu %1 frames vào %2").arg(saved).arg(QString::fromStdString(_recorder.sessionDir())));
    } else if (_sensor && _sensor->isOpen()) {
        const QString dir = resolveProjectRoot() + "/records/scan_" + QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
        if (_recorder.start(dir.toStdString(), _sensor->intrinsics(), 33, 48)) {
            _btn_record->setText("⏹ Dừng Ghi Dataset");
            appendLog("🔴 Bắt đầu ghi Ring-Buffer: " + dir);
        }
    }
}

void Zero2CADMainWindow::onVideoClicked(int u, int v) {
    if (!_latest_frame.valid()) return;
    const std::string lbl = _edit_obj_label->text().trimmed().isEmpty()
                                ? "unknown_obj"
                                : _edit_obj_label->text().trimmed().toStdString();
    const int id = _scene_mgr.spawnModelFreeFromClick(_latest_frame, cv::Point(u, v), lbl);
    if (id > 0) {
        if (auto* ft = _scene_mgr.activeModelFreeTracker()) {
            ft->setLiveTsdfEnabled(_chk_live_tsdf->isChecked());
        }
        appendLog(QString("🎯 Đã khởi tạo Point2Pose Model-Free Slot #%1 ('%2') tại (%3, %4)")
                      .arg(id).arg(QString::fromStdString(lbl)).arg(u).arg(v));
    } else {
        appendLog("⚠ Không đủ dữ liệu chiều sâu tại vị trí vừa click.");
    }
}

void Zero2CADMainWindow::onFrameTick() {
    if (!_sensor || !_sensor->isOpen()) return;
    RgbdFrame frame;
    if (!_sensor->grabFrame(frame) || !frame.valid()) return;
    _latest_frame = frame;
    ++_ui_tick_counter;

    if (_recorder.isRecording()) {
        _recorder.enqueue(frame);
    }

    if (auto* ft = _scene_mgr.activeModelFreeTracker()) {
        ft->setLiveTsdfEnabled(_chk_live_tsdf->isChecked());
    }

    const bool run_cad = _chk_run_cad->isChecked() && _scene_mgr.hasCadModel();
    const auto poses = _scene_mgr.processFrame(frame, run_cad);

    cv::Mat vis = frame.rgb.clone();
    _scene_mgr.drawSceneOverlay(vis, poses, frame.intrinsics);

    cv::Mat rgb_disp;
    cv::cvtColor(vis, rgb_disp, cv::COLOR_BGR2RGB);
    _video_view->setFrameSize(rgb_disp.cols, rgb_disp.rows);
    QImage qimg(rgb_disp.data, rgb_disp.cols, rgb_disp.rows, static_cast<int>(rgb_disp.step), QImage::Format_RGB888);
    _video_view->setPixmap(QPixmap::fromImage(qimg).scaled(
        _video_view->size(), Qt::KeepAspectRatio, Qt::FastTransformation));

    if (_viewport_3d->displayMode() == UnifiedViewport3D::DisplayMode::LivePointCloud) {
        _viewport_3d->updatePointCloudFromRgbd(frame, 2);
    } else if (auto* ft = _scene_mgr.activeModelFreeTracker(); ft && (_ui_tick_counter % 6 == 0)) {
        // Refresh growing 6-face TSDF mesh live on OpenGL!
        CanonicalMesh live_mesh = ft->extractLiveMesh(_chk_coverage_heatmap->isChecked());
        if (!live_mesh.empty()) {
            _viewport_3d->setCanonicalMesh(live_mesh, false, false);
        }
    }

    if (auto* ft = _scene_mgr.activeModelFreeTracker()) {
        _bar_coverage->setValue(static_cast<int>(std::round(ft->surfaceCoverageRatio() * 100.0f)));
    }

    if (_ui_tick_counter % 4 == 0) {
        QString tel = QString("Active Objects: %1\n").arg(poses.size());
        if (_scene_mgr.hasCadModel()) {
            tel += QString("CAD Latency: %1 ms (AI %2 ms)\n")
                       .arg(_scene_mgr.cadEstimator().lastTotalLatencyMs(), 0, 'f', 1)
                       .arg(_scene_mgr.cadEstimator().lastAiLatencyMs(), 0, 'f', 1);
        }
        if (auto* ft = _scene_mgr.activeModelFreeTracker()) {
            tel += QString("P2P Landmarks: %1 | Keyframes: %2 | %3 ms")
                       .arg(ft->landmarkCount())
                       .arg(ft->fusedKeyframesCount())
                       .arg(ft->lastLatencyMs(), 0, 'f', 1);
        }
        _lbl_telemetry->setText(tel);
    }
}

void Zero2CADMainWindow::onCrystallizeClicked() {
    auto* ft = _scene_mgr.activeModelFreeTracker();
    if (!ft) {
        QMessageBox::information(this, "Chưa có Vật Lạ", "Hãy click lên một vật thể trên video để quét trước khi kết tinh!");
        return;
    }
    CanonicalMesh cad = ft->crystallizeToCanonicalMesh();
    if (cad.empty()) {
        QMessageBox::warning(this, "Lưới rỗng", "Chưa tích hợp đủ dữ liệu TSDF để trích xuất lưới.");
        return;
    }

    const QString name = _edit_obj_label->text().trimmed().isEmpty() ? "crystallized_part" : _edit_obj_label->text().trimmed();
    const QString out_dir = resolveProjectRoot() + "/CAD_DATA/" + name;
    QDir().mkpath(out_dir);
    const QString out_ply = out_dir + "/" + name + "_raw_scan.ply";
    cad.saveBinaryPly(out_ply.toStdString());

    _current_mesh_path = out_ply;
    _viewport_3d->setCanonicalMesh(cad, true, true);
    _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
    _mode_tabs->setCurrentIndex(1);
    appendLog(QString("💎 Đã kết tinh lưới Canonical (%1 tam giác, đường chéo %2 mm) -> %3")
                  .arg(cad.triangleCount())
                  .arg(cad.bounding_diag_m * 1000.0, 0, 'f', 1)
                  .arg(out_ply));
}

void Zero2CADMainWindow::onOpenMeshFileClicked() {
    const QString path = QFileDialog::getOpenFileName(
        this, "Mở File 3D CAD / Mesh", resolveProjectRoot(), "3D Models (*.ply *.stl *.obj)");
    if (path.isEmpty()) return;
    if (_viewport_3d->loadMeshFile(path)) {
        _current_mesh_path = path;
    }
}

void Zero2CADMainWindow::onSavePlyClicked() {
    if (!_viewport_3d->hasMesh()) return;
    const QString path = QFileDialog::getSaveFileName(this, "Lưu Binary PLY", _current_mesh_path, "PLY (*.ply)");
    if (!path.isEmpty() && _viewport_3d->savePlyFile(path)) {
        _current_mesh_path = path;
        appendLog("💾 Đã lưu PLY: " + path);
    }
}

void Zero2CADMainWindow::onSaveObjClicked() {
    if (!_viewport_3d->hasMesh()) return;
    const QString path = QFileDialog::getSaveFileName(this, "Xuất Wavefront OBJ", "model.obj", "OBJ (*.obj)");
    if (!path.isEmpty() && _viewport_3d->saveObjFile(path)) {
        appendLog("📤 Đã xuất OBJ: " + path);
    }
}

void Zero2CADMainWindow::onPostProcessCadClicked() {
    if (!_viewport_3d->hasMesh()) {
        QMessageBox::information(this, "Thông báo", "Chưa có lưới 3D trong Viewport!");
        return;
    }
    if (_current_mesh_path.isEmpty()) {
        _current_mesh_path = resolveProjectRoot() + "/CAD_DATA/temp_input.ply";
    }
    _viewport_3d->savePlyFile(_current_mesh_path);

    const QFileInfo fi(_current_mesh_path);
    const QString out_path = fi.absolutePath() + "/" + fi.completeBaseName() + "_crystallized.ply";
    const QString script = resolveProjectRoot() + "/python/cad_postprocess/crystallize_cad.py";

    _btn_postprocess_py->setEnabled(false);
    auto* proc = new QProcess(this);
    proc->start(resolvePythonBin(), {script, _current_mesh_path, "-o", out_path});
    connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this, proc, out_path](int code, QProcess::ExitStatus) {
                _btn_postprocess_py->setEnabled(true);
                const QString out = QString::fromUtf8(proc->readAllStandardOutput()).trimmed();
                if (code == 0 && QFile::exists(out_path)) {
                    _current_mesh_path = out_path;
                    _viewport_3d->loadMeshFile(out_path);
                    appendLog("✨ Hậu xử lý CAD hoàn tất: " + out);
                } else {
                    appendLog("❌ Hậu xử lý CAD lỗi: " + QString::fromUtf8(proc->readAllStandardError()));
                }
                proc->deleteLater();
            });
}

void Zero2CADMainWindow::onCompileHierarchyClicked() {
    if (!_viewport_3d->hasMesh()) return;
    const CanonicalMesh m = _viewport_3d->exportCanonicalMesh();
    const QString name = _edit_obj_label->text().trimmed().isEmpty() ? "part_cad" : _edit_obj_label->text().trimmed();
    const QString out_dir = resolveProjectRoot() + "/CAD_DATA/" + name;

    CADHierarchySummary sum;
    if (CADHierarchyBuilder::exportCanonicalBundle(m, out_dir.toStdString(), name.toStdString(), &sum)) {
        appendLog(QString("✅ Đã xuất Canonical CAD Hierarchy '%1': %2 tam giác, %3 vùng phẳng/cong, đối xứng=%4, diag=%5 mm")
                      .arg(name)
                      .arg(sum.num_triangles)
                      .arg(sum.num_regions)
                      .arg(QString::fromStdString(sum.symmetry_type))
                      .arg(sum.bounding_diag_m * 1000.0, 0, 'f', 1));
    }
}

void Zero2CADMainWindow::onLoadOnnxClicked() {
    const QString path = QFileDialog::getOpenFileName(
        this, "Chọn Gói Mô Hình .onnx", resolveProjectRoot() + "/models", "ONNX Package (*.onnx)");
    if (path.isEmpty()) return;

    if (_scene_mgr.loadCadModelOnnx(path.toStdString(), _chk_multi_inst->isChecked(), _chk_temporal->isChecked())) {
        _lbl_loaded_onnx->setText(QString("✅ Model: %1\nDiag: %2 mm")
                                      .arg(QString::fromStdString(_scene_mgr.cadEstimator().modelName()))
                                      .arg(_scene_mgr.cadEstimator().realBoundingDiagM() * 1000.0, 0, 'f', 1));
        appendLog("📦 Đã nạp nóng ONNX thành công: " + path);
    } else {
        QMessageBox::warning(this, "Lỗi nạp ONNX", "Không thể giải nén hoặc khởi tạo phiên ONNX: " + path);
    }
}

} // namespace z2c
