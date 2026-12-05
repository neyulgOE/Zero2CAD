#include "Zero2CADMainWindow.h"

#include <QAction>
#include <QApplication>
#include <QDateTime>
#include <QDir>
#include <QDirIterator>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QFrame>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QImage>
#include <QJsonDocument>
#include <QJsonObject>
#include <QKeyEvent>
#include <QMenu>
#include <QMessageBox>
#include <QPixmap>
#include <QRegularExpression>
#include <QScrollArea>
#include <QShortcut>
#include <QStandardPaths>
#include <QToolButton>
#include <QVBoxLayout>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cmath>
#include <fstream>

namespace z2c {

namespace {
constexpr double kPi = 3.14159265358979323846;
} // namespace

Zero2CADMainWindow::Zero2CADMainWindow(QWidget* parent) : QMainWindow(parent) {
    setWindowTitle("Zero2CAD Studio v2.0 — Quét 3D • Train AI • Nhận Diện 6DoF • Point2Pose");
    resize(1500, 910);

    setupUi();
    populateSourcesCombo();
    populateOfflineRecordsCombo();
    populateCadFilesList();
    populateOnnxModelsList();

    startInferWorker();

    _stream_timer = new QTimer(this);
    _stream_timer->setInterval(25);
    connect(_stream_timer, &QTimer::timeout, this, &Zero2CADMainWindow::onStreamTick);

    new QShortcut(QKeySequence(Qt::Key_Space), this, SLOT(onPlayPauseClicked()));
    new QShortcut(QKeySequence::Undo, this, [this] {
        if (_viewport_3d && _viewport_stage->isVisible()) _viewport_3d->undo();
    });

    switchWorkspace(_list_onnx->count() > 0 ? ModeRun6DoF : ModeCadTrain);
}

Zero2CADMainWindow::~Zero2CADMainWindow() {
    if (_stream_timer) _stream_timer->stop();
    stopInferWorker();
    if (_offline_recon_proc && _offline_recon_proc->state() != QProcess::NotRunning) {
        _offline_recon_proc->kill();
        _offline_recon_proc->waitForFinished(400);
    }
    if (_train_proc && _train_proc->state() != QProcess::NotRunning) {
        _train_proc->kill();
        _train_proc->waitForFinished(400);
    }
    if (_recorder.isRecording()) _recorder.stop();
    if (_sensor) _sensor->close();
}

void Zero2CADMainWindow::keyPressEvent(QKeyEvent* e) {
    if (e->key() == Qt::Key_1) switchWorkspace(ModeScan3D);
    else if (e->key() == Qt::Key_2) switchWorkspace(ModeCadTrain);
    else if (e->key() == Qt::Key_3) switchWorkspace(ModeRun6DoF);
    else if (e->key() == Qt::Key_4) switchWorkspace(ModePoint2Pose);
    else QMainWindow::keyPressEvent(e);
}

QString Zero2CADMainWindow::resolveProjectRoot() const {
    QDir d(QCoreApplication::applicationDirPath());
    for (int i = 0; i < 4; ++i) {
        if (d.exists("python") || d.exists("models")) return d.absolutePath();
        if (!d.cdUp()) break;
    }
    return QDir::currentPath();
}

QString Zero2CADMainWindow::resolvePythonBin() const {
    const QDir root(resolveProjectRoot());
    for (const char* rel : {".venv_v2/bin/python3", "../TMVisionaryViewerApp/.venv_v2/bin/python3"}) {
        const QString p = root.absoluteFilePath(QString::fromUtf8(rel));
        if (QFile::exists(p)) return p;
    }
    return QStandardPaths::findExecutable("python3");
}

// ─── UI Construction (Progressive Disclosure, Zero Button Sprawl!) ──────────

void Zero2CADMainWindow::setupUi() {
    setStyleSheet(R"(
        QMainWindow, QWidget { background-color:#0b0f17; color:#e2e8f0; font-family:'Inter','Segoe UI',sans-serif; font-size:12px; }
        QGroupBox { background:#111827; border:1px solid #1f2937; border-radius:8px; margin-top:10px; padding:11px 10px 9px 10px; font-weight:bold; color:#93c5fd; }
        QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 5px; background:#0b0f17; }
        QPushButton, QToolButton { background:#1e293b; color:#f8fafc; border:1px solid #334155; border-radius:6px; padding:5px 10px; font-weight:600; min-height:26px; }
        QPushButton:hover, QToolButton:hover { background:#2b3b54; border-color:#60a5fa; }
        QPushButton:disabled { background:#131822; color:#475569; border-color:#1e293b; }
        QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox { background:#0f172a; color:#f8fafc; border:1px solid #334155; border-radius:6px; padding:4px 8px; min-height:26px; }
        QListWidget { background:#0f172a; border:1px solid #1e293b; border-radius:6px; padding:3px; outline:none; }
        QListWidget::item { padding:6px 8px; border-radius:5px; margin-bottom:2px; }
        QListWidget::item:hover { background:#1e293b; }
        QListWidget::item:selected { background:#2563eb; color:white; font-weight:bold; }
        QTabWidget::pane { border:1px solid #1f2937; border-radius:7px; background:#111827; padding:6px; }
        QTabBar::tab { background:#0f172a; color:#94a3b8; border:1px solid #1f2937; padding:6px 10px; border-top-left-radius:6px; border-top-right-radius:6px; font-weight:600; }
        QTabBar::tab:selected { background:#1e3a8a; color:#ffffff; border-color:#3b82f6; }
        QProgressBar { border:1px solid #334155; border-radius:5px; background:#0f172a; color:#f8fafc; text-align:center; height:20px; font-weight:bold; font-size:11px; }
        QProgressBar::chunk { background:#10b981; border-radius:4px; }
        QScrollArea { border:none; background:transparent; }
    )");

    auto* central = new QWidget(this);
    auto* root_vl = new QVBoxLayout(central);
    root_vl->setContentsMargins(8, 6, 8, 6);
    root_vl->setSpacing(6);

    // ═══ 1. SINGLE CLEAN TOP BAR (Brand | 4 Workspaces | Unified Source) ════
    auto* top_bar = new QFrame;
    top_bar->setFixedHeight(46);
    top_bar->setStyleSheet("QFrame { background:#111827; border:1px solid #1f2937; border-radius:8px; }");
    auto* top_hl = new QHBoxLayout(top_bar);
    top_hl->setContentsMargins(10, 4, 10, 4);
    top_hl->setSpacing(6);

    auto* brand = new QLabel("◆ Zero2CAD");
    brand->setStyleSheet("font-size:15px; font-weight:900; color:#38bdf8; border:none;");

    auto* btn_demo = new QPushButton("⚡ Demo Mẫu");
    btn_demo->setToolTip("Nạp nhanh Model Hokori + File .bag mẫu để kiểm thử nhận diện ngay!");
    btn_demo->setStyleSheet(
        "QPushButton { background:#d97706; border-color:#f59e0b; color:white; font-weight:800; padding:5px 10px; }"
        "QPushButton:hover { background:#f59e0b; }");
    connect(btn_demo, &QPushButton::clicked, this, &Zero2CADMainWindow::onQuickDemoClicked);

    _ws_btn_group = new QButtonGroup(this);
    _ws_btn_group->setExclusive(true);
    auto addWsTab = [&](const QString& label, int id) {
        auto* b = new QPushButton(label);
        b->setCheckable(true);
        b->setStyleSheet(
            "QPushButton { background:#1e293b; color:#cbd5e1; border:1px solid #334155; border-radius:6px; padding:5px 11px; }"
            "QPushButton:checked { background:#2563eb; color:white; border:1px solid #60a5fa; font-weight:800; }");
        _ws_btn_group->addButton(b, id);
        top_hl->addWidget(b);
    };

    top_hl->addWidget(brand);
    top_hl->addWidget(btn_demo);
    top_hl->addStretch(1);
    addWsTab("① 📷 Quét && Dựng 3D", ModeScan3D);
    addWsTab("② 🧠 Chuẩn Bị && Train AI", ModeCadTrain);
    addWsTab("③ 🎯 Nhận Diện 6DoF", ModeRun6DoF);
    addWsTab("④ ⚡ Bám Vật Lạ", ModePoint2Pose);
    connect(_ws_btn_group, QOverload<int>::of(&QButtonGroup::idClicked), this, &Zero2CADMainWindow::switchWorkspace);
    top_hl->addStretch(1);

    _combo_sources = new QComboBox;
    _combo_sources->setMinimumWidth(245);
    connect(_combo_sources, QOverload<int>::of(&QComboBox::activated), this, &Zero2CADMainWindow::onSourceComboActivated);

    _btn_play_pause = new QPushButton("⏸");
    _btn_play_pause->setFixedWidth(34);
    _btn_play_pause->setEnabled(false);
    _btn_play_pause->setToolTip("Phát / Tạm dừng (Space)");
    connect(_btn_play_pause, &QPushButton::clicked, this, &Zero2CADMainWindow::onPlayPauseClicked);

    _btn_record = new QPushButton("🔴 Quay");
    _btn_record->setEnabled(false);
    _btn_record->setToolTip("Ghi Dataset RGB-D vào thư mục records/");
    connect(_btn_record, &QPushButton::clicked, this, &Zero2CADMainWindow::onRecordToggled);

    _btn_snapshot = new QPushButton("📸");
    _btn_snapshot->setFixedWidth(34);
    _btn_snapshot->setEnabled(false);
    _btn_snapshot->setToolTip("Chụp nhanh cặp color.png + depth.png + intrinsics.json");
    connect(_btn_snapshot, &QPushButton::clicked, this, &Zero2CADMainWindow::onSnapshotClicked);

    top_hl->addWidget(_combo_sources);
    top_hl->addWidget(_btn_play_pause);
    top_hl->addWidget(_btn_record);
    top_hl->addWidget(_btn_snapshot);
    root_vl->addWidget(top_bar);

    // ═══ 2. MAIN WORKSPACE AREA (Center Stage | Right Contextual Panel) ═════
    auto* body_hl = new QHBoxLayout;
    body_hl->setSpacing(8);

    _center_splitter = new QSplitter(Qt::Horizontal);

    // ─── Left/Center Stage: Slim Layer Pill Bar + SmartVideoCanvas + Depth ──
    _video_stage = new QWidget;
    auto* vs_vl = new QVBoxLayout(_video_stage);
    vs_vl->setContentsMargins(0, 0, 0, 0);
    vs_vl->setSpacing(4);

    _video_pill_bar = new QWidget;
    auto* pb_hl = new QHBoxLayout(_video_pill_bar);
    pb_hl->setContentsMargins(4, 0, 4, 0);
    pb_hl->setSpacing(8);

    auto makePillChk = [](const QString& txt, bool def_on) {
        auto* c = new QCheckBox(txt);
        c->setChecked(def_on);
        c->setStyleSheet("QCheckBox { color:#cbd5e1; font-size:11px; font-weight:600; spacing:4px; }");
        return c;
    };
    _pill_obb    = makePillChk("Hộp 3D", true);
    _pill_wire   = makePillChk("Cạnh CAD", true);
    _pill_axes   = makePillChk("Trục && HUD", true);
    _pill_pts    = makePillChk("Điểm 3D", false);
    _pill_depth  = makePillChk("Kèm Depth", false);
    _pill_3d_fov = makePillChk("Kèm 3D FOV", false);

    _btn_clear_roi = new QPushButton("✂ Xóa ROI");
    _btn_clear_roi->setFixedHeight(22);
    _btn_clear_roi->setStyleSheet("QPushButton { background:#78350f; border-color:#f59e0b; color:#fef3c7; font-size:10px; padding:2px 8px; }");
    _btn_clear_roi->hide();

    pb_hl->addWidget(new QLabel("Hiển thị:"));
    pb_hl->addWidget(_pill_obb);
    pb_hl->addWidget(_pill_wire);
    pb_hl->addWidget(_pill_axes);
    pb_hl->addWidget(_pill_pts);
    pb_hl->addSpacing(8);
    pb_hl->addWidget(_pill_depth);
    pb_hl->addWidget(_pill_3d_fov);
    pb_hl->addWidget(_btn_clear_roi);
    pb_hl->addStretch(1);

    auto* canvas_row = new QHBoxLayout;
    canvas_row->setContentsMargins(0, 0, 0, 0);
    canvas_row->setSpacing(6);
    _video_canvas = new SmartVideoCanvas;
    _depth_label = new QLabel("Depth Z16");
    _depth_label->setAlignment(Qt::AlignCenter);
    _depth_label->setMinimumWidth(250);
    _depth_label->setStyleSheet("QLabel { background:#080b12; border:1px solid #1e293b; border-radius:8px; color:#64748b; }");
    _depth_label->hide();

    canvas_row->addWidget(_video_canvas, 3);
    canvas_row->addWidget(_depth_label, 2);

    vs_vl->addWidget(_video_pill_bar);
    vs_vl->addLayout(canvas_row, 1);

    auto syncCanvasFlags = [this] {
        OverlayStyleFlags f;
        f.show_obb_box = _pill_obb->isChecked();
        f.show_cad_wireframe = _pill_wire->isChecked();
        f.show_axes_and_hud = _pill_axes->isChecked();
        f.show_segmented_cloud = _pill_pts->isChecked();
        f.show_ground_truth = true;
        _video_canvas->setOverlayFlags(f);
        _depth_label->setVisible(_pill_depth->isChecked());
        if (_mode == ModeRun6DoF) {
            _viewport_stage->setVisible(_pill_3d_fov->isChecked());
        }
        refreshDisplayViews();
    };
    connect(_pill_obb, &QCheckBox::toggled, this, syncCanvasFlags);
    connect(_pill_wire, &QCheckBox::toggled, this, syncCanvasFlags);
    connect(_pill_axes, &QCheckBox::toggled, this, syncCanvasFlags);
    connect(_pill_pts, &QCheckBox::toggled, this, syncCanvasFlags);
    connect(_pill_depth, &QCheckBox::toggled, this, syncCanvasFlags);
    connect(_pill_3d_fov, &QCheckBox::toggled, this, syncCanvasFlags);
    connect(_btn_clear_roi, &QPushButton::clicked, _video_canvas, &SmartVideoCanvas::clearRoi);

    connect(_video_canvas, &SmartVideoCanvas::pointClicked, this, &Zero2CADMainWindow::onCanvasPointClicked);
    connect(_video_canvas, &SmartVideoCanvas::boxSelected, this, &Zero2CADMainWindow::onCanvasBoxSelected);
    connect(_video_canvas, &SmartVideoCanvas::roiChanged, this, &Zero2CADMainWindow::onCanvasRoiChanged);

    // ─── Right Half of Center Stage: Compact 3D Viewport (Dropdown Menus!) ──
    _viewport_stage = new QWidget;
    auto* vp_vl = new QVBoxLayout(_viewport_stage);
    vp_vl->setContentsMargins(0, 0, 0, 0);
    vp_vl->setSpacing(4);

    auto* vp_bar = new QHBoxLayout;
    vp_bar->setSpacing(5);

    _viewport_3d = new UnifiedViewport3D;
    connect(_viewport_3d, &UnifiedViewport3D::statusMessage, this, &Zero2CADMainWindow::appendLog);

    auto* btn_center = new QPushButton("Căn Giữa");
    btn_center->setFixedHeight(26);
    connect(btn_center, &QPushButton::clicked, _viewport_3d, &UnifiedViewport3D::autoCenter);

    // Single Camera Preset Menu Button instead of 6 separate buttons!
    auto* btn_views = new QToolButton;
    btn_views->setText("Góc Nhìn ▾");
    btn_views->setPopupMode(QToolButton::InstantPopup);
    btn_views->setFixedHeight(26);
    auto* menu_views = new QMenu(btn_views);
    auto addViewAct = [&](const QString& name, int preset) {
        connect(menu_views->addAction(name), &QAction::triggered, this, [this, preset] { _viewport_3d->setViewPreset(preset); });
    };
    addViewAct("Góc Nghiêng 3D (Iso)", 4);
    addViewAct("Mặt Trước (Front)", 2);
    addViewAct("Mặt Sau (Back)", 5);
    addViewAct("Mặt Trên (Top)", 1);
    addViewAct("Mặt Phải (Right)", 3);
    addViewAct("Mặt Trái (Left)", 6);
    btn_views->setMenu(menu_views);

    _btn_vp_eraser = new QPushButton("✂ Tẩy Vùng");
    _btn_vp_eraser->setCheckable(true);
    _btn_vp_eraser->setFixedHeight(26);
    _btn_vp_eraser->setStyleSheet("QPushButton:checked { background:#d97706; border-color:#f59e0b; color:white; }");
    connect(_btn_vp_eraser, &QPushButton::toggled, _viewport_3d, &UnifiedViewport3D::setEraserMode);

    auto* btn_clean = new QPushButton("🧹 Lọc Rác");
    btn_clean->setFixedHeight(26);
    connect(btn_clean, &QPushButton::clicked, _viewport_3d, &UnifiedViewport3D::autoCleanLargestComponent);

    auto* btn_undo = new QPushButton("↩");
    btn_undo->setFixedWidth(30);
    btn_undo->setFixedHeight(26);
    btn_undo->setToolTip("Hoàn tác (Ctrl+Z)");
    connect(btn_undo, &QPushButton::clicked, _viewport_3d, &UnifiedViewport3D::undo);

    auto* chk_wire = new QCheckBox("Khung dây");
    auto* chk_white = new QCheckBox("Nền sáng");
    _chk_vp_heatmap = new QCheckBox("Màu độ phủ");
    _chk_vp_heatmap->setChecked(true);
    connect(chk_wire, &QCheckBox::toggled, _viewport_3d, &UnifiedViewport3D::setWireframeMode);
    connect(chk_white, &QCheckBox::toggled, _viewport_3d, &UnifiedViewport3D::setWhiteBackground);

    // Single File I/O Menu Button instead of 4 separate export buttons!
    auto* btn_mesh_io = new QToolButton;
    btn_mesh_io->setText("Tệp 3D ▾");
    btn_mesh_io->setPopupMode(QToolButton::InstantPopup);
    btn_mesh_io->setFixedHeight(26);
    auto* menu_io = new QMenu(btn_mesh_io);
    connect(menu_io->addAction("📂 Mở File 3D (.stl / .ply / .obj)..."), &QAction::triggered, this, &Zero2CADMainWindow::onOpenExternalMeshClicked);
    connect(menu_io->addAction("💾 Lưu Nhị Phân PLY..."), &QAction::triggered, this, [this] {
        if (!_viewport_3d->hasMesh()) return;
        const QString p = QFileDialog::getSaveFileName(this, "Lưu PLY", _current_mesh_path, "PLY (*.ply)");
        if (!p.isEmpty() && _viewport_3d->savePlyFile(p)) { _current_mesh_path = p; appendLog("💾 Đã lưu: " + p); }
    });
    connect(menu_io->addAction("📤 Xuất CAD Wavefront OBJ..."), &QAction::triggered, this, [this] {
        if (!_viewport_3d->hasMesh()) return;
        const QString p = QFileDialog::getSaveFileName(this, "Xuất OBJ", "model.obj", "OBJ (*.obj)");
        if (!p.isEmpty() && _viewport_3d->saveObjFile(p)) appendLog("📤 Đã xuất OBJ: " + p);
    });
    connect(menu_io->addAction("🖼 Chụp Ảnh Khung 3D (.png)..."), &QAction::triggered, this, [this] {
        const QString p = QFileDialog::getSaveFileName(this, "Lưu Ảnh 3D", "viewport_3d.png", "PNG (*.png)");
        if (!p.isEmpty() && _viewport_3d->saveScreenshotPng(p)) appendLog("🖼 Đã chụp ảnh 3D: " + p);
    });
    btn_mesh_io->setMenu(menu_io);

    vp_bar->addWidget(btn_center);
    vp_bar->addWidget(btn_views);
    vp_bar->addWidget(_btn_vp_eraser);
    vp_bar->addWidget(btn_clean);
    vp_bar->addWidget(btn_undo);
    vp_bar->addWidget(chk_wire);
    vp_bar->addWidget(chk_white);
    vp_bar->addWidget(_chk_vp_heatmap);
    vp_bar->addStretch(1);
    vp_bar->addWidget(btn_mesh_io);

    vp_vl->addLayout(vp_bar);
    vp_vl->addWidget(_viewport_3d, 1);

    _center_splitter->addWidget(_video_stage);
    _center_splitter->addWidget(_viewport_stage);
    _center_splitter->setSizes({580, 520});
    body_hl->addWidget(_center_splitter, 1);

    // ─── Right Contextual Stack (Wrapped in clean ScrollArea, 368px wide) ───
    _right_stack = new QStackedWidget;
    _right_stack->addWidget(buildWorkspaceScanPage());
    _right_stack->addWidget(buildWorkspaceTrainPage());
    _right_stack->addWidget(buildWorkspaceRun6DoFPage());
    _right_stack->addWidget(buildWorkspacePoint2PosePage());

    auto* right_scroll = new QScrollArea;
    right_scroll->setWidgetResizable(true);
    right_scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    right_scroll->setFixedWidth(372);
    right_scroll->setWidget(_right_stack);
    body_hl->addWidget(right_scroll);

    root_vl->addLayout(body_hl, 1);

    // ═══ 3. COLLAPSIBLE FOOTER BAR ══════════════════════════════════════════
    auto* footer_hl = new QHBoxLayout;
    _btn_toggle_log = new QPushButton("▸ Nhật ký");
    _btn_toggle_log->setFixedHeight(22);
    _btn_toggle_log->setCheckable(true);
    _lbl_footer = new QLabel("Sẵn sàng • Phím tắt: [1–4] Chuyển phân hệ  |  [Space] Tạm dừng  |  [Chuột trái kéo] Khoanh ROI / Chọn vật");
    _lbl_footer->setStyleSheet("color:#94a3b8; font-size:11px;");
    footer_hl->addWidget(_btn_toggle_log);
    footer_hl->addSpacing(6);
    footer_hl->addWidget(_lbl_footer, 1);
    root_vl->addLayout(footer_hl);

    _log_console = new QPlainTextEdit;
    _log_console->setReadOnly(true);
    _log_console->setFixedHeight(115);
    _log_console->setStyleSheet("QPlainTextEdit { background:#080c14; color:#cbd5e1; border:1px solid #1e293b; border-radius:6px; font-family:monospace; font-size:11px; }");
    _log_console->hide();
    connect(_btn_toggle_log, &QPushButton::toggled, this, [this](bool open) {
        _btn_toggle_log->setText(open ? "▾ Ẩn nhật ký" : "▸ Nhật ký");
        _log_console->setVisible(open);
    });
    root_vl->addWidget(_log_console);

    setCentralWidget(central);
}

QWidget* Zero2CADMainWindow::buildWorkspaceScanPage() {
    auto* page = new QWidget;
    auto* vl = new QVBoxLayout(page);
    vl->setContentsMargins(2, 0, 4, 0);
    vl->setSpacing(8);

    _scan_tabs = new QTabWidget;

    // Sub-tab A: Online Point2Pose Live TSDF Scan
    auto* tab_live = new QWidget;
    auto* tl_vl = new QVBoxLayout(tab_live);
    tl_vl->setSpacing(6);
    auto* hint_live = new QLabel(
        "Quét kiểu Point2Pose: Camera để cố định, tay cầm xoay vật (hoặc đặt bàn xoay) — "
        "hoặc cầm camera đi quanh vật.\n"
        "👉 Click hoặc Kéo khung quanh vật trên Video để tách nền & đắp lưới 3D trực tiếp!");
    hint_live->setWordWrap(true);
    hint_live->setStyleSheet("color:#cbd5e1; font-size:11px; line-height:1.35;");
    _edit_live_scan_name = new QLineEdit("vat_quet_moi");
    _bar_live_cov = new QProgressBar;
    _bar_live_cov->setRange(0, 100);
    _bar_live_cov->setValue(0);
    _bar_live_cov->setTextVisible(true);
    _bar_live_cov->setFormat("Độ phủ các mặt: %p%");
    _lbl_live_scan_hint = new QLabel("⚪ Chưa chọn vật trên khung Video.");
    _lbl_live_scan_hint->setWordWrap(true);
    _lbl_live_scan_hint->setStyleSheet("color:#fbbf24; font-size:11px; font-weight:600;");

    auto* btn_finish_live = new QPushButton("💎 Kết Tinh Thành Mesh CAD");
    btn_finish_live->setStyleSheet("QPushButton { background:#059669; border-color:#10b981; color:white; min-height:32px; }");
    auto* btn_reset_live = new QPushButton("↺ Quét lại từ đầu");

    tl_vl->addWidget(hint_live);
    tl_vl->addWidget(new QLabel("Tên vật thể:"));
    tl_vl->addWidget(_edit_live_scan_name);
    tl_vl->addWidget(_bar_live_cov);
    tl_vl->addWidget(_lbl_live_scan_hint);
    tl_vl->addWidget(btn_finish_live);
    tl_vl->addWidget(btn_reset_live);

    connect(btn_finish_live, &QPushButton::clicked, this, &Zero2CADMainWindow::onFinishLiveScanClicked);
    connect(btn_reset_live, &QPushButton::clicked, this, [this] {
        _scene_mgr.clearModelFreeObjects();
        _latest_poses.clear();
        _scan_has_mesh = false;
        _viewport_3d->clearMesh();
        _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::LivePointCloud);
        if (_latest_frame.valid()) {
            _viewport_3d->updatePointCloudFromRgbd(_latest_frame, 2);
            _viewport_3d->autoCenter();
        }
        _bar_live_cov->setValue(0);
        _lbl_live_scan_hint->setText("⚪ Đã đặt lại. Click hoặc Kéo khung chọn vật trên Video.");
        refreshDisplayViews();
    });

    // Sub-tab B: Offline High-Precision Reconstruction (TMVisionary Pipeline v2.0)
    auto* tab_off = new QWidget;
    auto* to_vl = new QVBoxLayout(tab_off);
    to_vl->setSpacing(6);

    _combo_offline_records = new QComboBox;
    auto* rec_row = new QHBoxLayout;
    rec_row->addWidget(_combo_offline_records, 1);
    auto* btn_pick_rec = new QPushButton("📂");
    btn_pick_rec->setFixedWidth(34);
    rec_row->addWidget(btn_pick_rec);

    _combo_offline_mode = new QComboBox;
    _combo_offline_mode->addItem("Cầm tay xoay quanh vật (GLOMAP SfM)", "sfm");
    _combo_offline_mode->addItem("Bàn xoay 360° (Turntable)", "turntable");

    _edit_offline_prompt = new QLineEdit("box, cup, bottle, object");
    _edit_offline_prompt->setPlaceholderText("Từ khóa YOLOWorld + SAM2...");
    _chk_offline_promptda = new QCheckBox("Tinh chỉnh chiều sâu PromptDA (±5mm)");
    _chk_offline_promptda->setChecked(true);

    _btn_offline_run = new QPushButton("🚀 Dựng Mesh Độ Chính Xác Cao");
    _btn_offline_run->setStyleSheet("QPushButton { background:#2563eb; border-color:#60a5fa; color:white; min-height:32px; }");
    _bar_offline_prog = new QProgressBar;
    _bar_offline_prog->setRange(0, 100);
    _bar_offline_prog->hide();

    to_vl->addWidget(new QLabel("Bản ghi RGB-D (records/):"));
    to_vl->addLayout(rec_row);
    to_vl->addWidget(new QLabel("Chế độ quét:"));
    to_vl->addWidget(_combo_offline_mode);
    to_vl->addWidget(new QLabel("Từ khóa tách nền AI (YOLOWorld + SAM2):"));
    to_vl->addWidget(_edit_offline_prompt);
    to_vl->addWidget(_chk_offline_promptda);
    to_vl->addWidget(_btn_offline_run);
    to_vl->addWidget(_bar_offline_prog);

    connect(btn_pick_rec, &QPushButton::clicked, this, [this] {
        const QString d = QFileDialog::getExistingDirectory(this, "Chọn thư mục Dataset RGB-D", resolveProjectRoot() + "/records");
        if (!d.isEmpty()) {
            _combo_offline_records->addItem(QFileInfo(d).fileName(), d);
            _combo_offline_records->setCurrentIndex(_combo_offline_records->count() - 1);
        }
    });
    connect(_btn_offline_run, &QPushButton::clicked, this, &Zero2CADMainWindow::onRunOfflineReconstructClicked);

    _scan_tabs->addTab(tab_live, "⚡ Quét Trực Tiếp");
    _scan_tabs->addTab(tab_off, "🎯 Dựng Offline SfM");
    vl->addWidget(_scan_tabs);

    // Card 2: 6-Option Mesh-to-CAD Post-Processing (with Progressive Disclosure!)
    auto* grp_post = new QGroupBox("Chuẩn Hóa Hình Học Mesh → CAD");
    auto* gp_vl = new QVBoxLayout(grp_post);
    _btn_postprocess_cad = new QPushButton("✨ Làm Mịn && Sắc Cạnh Chuẩn CAD");
    _btn_postprocess_cad->setStyleSheet("QPushButton { background:#0f766e; border-color:#14b8a6; color:white; min-height:32px; }");

    auto* drawer_pp = new CollapsibleDrawer("Tùy chỉnh 6 bước xử lý hình học");
    auto* pp_grid = new QGridLayout;
    _chk_pp_bilateral  = new QCheckBox("Mịn giữ cạnh");   _chk_pp_bilateral->setChecked(true);
    _chk_pp_fill_holes = new QCheckBox("Vá lỗ thủng");    _chk_pp_fill_holes->setChecked(true);
    _chk_pp_cap_base   = new QCheckBox("Bịt đáy phẳng");  _chk_pp_cap_base->setChecked(true);
    _chk_pp_solidify   = new QCheckBox("Tạo dày 3mm");    _chk_pp_solidify->setChecked(false);
    _chk_pp_sharpen    = new QCheckBox("Sắc cạnh phẳng"); _chk_pp_sharpen->setChecked(true);
    _chk_pp_align_mm   = new QCheckBox("Chuẩn hóa mm");   _chk_pp_align_mm->setChecked(false);
    pp_grid->addWidget(_chk_pp_bilateral, 0, 0);
    pp_grid->addWidget(_chk_pp_fill_holes, 0, 1);
    pp_grid->addWidget(_chk_pp_cap_base, 1, 0);
    pp_grid->addWidget(_chk_pp_solidify, 1, 1);
    pp_grid->addWidget(_chk_pp_sharpen, 2, 0);
    pp_grid->addWidget(_chk_pp_align_mm, 2, 1);
    drawer_pp->contentLayout()->addLayout(pp_grid);

    auto* btn_to_train = new QPushButton("➡ Đưa Mesh Đang Mở Sang Bước ② Train AI");
    gp_vl->addWidget(_btn_postprocess_cad);
    gp_vl->addWidget(drawer_pp);
    gp_vl->addWidget(btn_to_train);
    vl->addWidget(grp_post);
    vl->addStretch(1);

    connect(_btn_postprocess_cad, &QPushButton::clicked, this, &Zero2CADMainWindow::onRunCadPostprocessClicked);
    connect(btn_to_train, &QPushButton::clicked, this, [this] {
        if (!_viewport_3d->hasMesh()) {
            QMessageBox::information(this, "Chưa có Mesh", "Hãy quét hoặc mở một Mesh 3D trước!");
            return;
        }
        const QString name = _edit_live_scan_name->text().trimmed().isEmpty() ? "vat_quet_moi" : _edit_live_scan_name->text().trimmed();
        const QString dir = resolveProjectRoot() + "/CAD_DATA/" + name;
        QDir().mkpath(dir);
        const QString ply = dir + "/" + name + "_mesh.ply";
        _viewport_3d->savePlyFile(ply);
        _current_mesh_path = ply;
        _edit_train_name->setText(name);
        populateCadFilesList();
        switchWorkspace(ModeCadTrain);
    });

    return page;
}

QWidget* Zero2CADMainWindow::buildWorkspaceTrainPage() {
    auto* page = new QWidget;
    auto* vl = new QVBoxLayout(page);
    vl->setContentsMargins(2, 0, 4, 0);
    vl->setSpacing(8);

    // Card 1: CAD Asset Selection & Clean Topology Tools
    auto* grp_cad = new QGroupBox("1. Mô Hình CAD Đầu Vào (CAD_DATA)");
    auto* gc_vl = new QVBoxLayout(grp_cad);
    _list_cad = new QListWidget;
    _list_cad->setMaximumHeight(165);

    auto* cad_btn_row = new QHBoxLayout;
    auto* btn_open = new QPushButton("📂 Mở File");
    _btn_region_colors = new QPushButton("🎨 Vùng Phẳng");
    _btn_region_colors->setCheckable(true);
    auto* btn_sym = new QPushButton("⚙ Hướng && Đối Xứng...");
    cad_btn_row->addWidget(btn_open);
    cad_btn_row->addWidget(_btn_region_colors);
    cad_btn_row->addWidget(btn_sym);

    gc_vl->addWidget(_list_cad);
    gc_vl->addLayout(cad_btn_row);
    vl->addWidget(grp_cad);

    connect(_list_cad, &QListWidget::itemClicked, this, &Zero2CADMainWindow::onCadListClicked);
    connect(btn_open, &QPushButton::clicked, this, &Zero2CADMainWindow::onOpenExternalMeshClicked);
    connect(_btn_region_colors, &QPushButton::toggled, this, &Zero2CADMainWindow::onToggleRegionColorsClicked);
    connect(btn_sym, &QPushButton::clicked, this, &Zero2CADMainWindow::onOpenOrientationSymmetryDialog);

    // Card 2: Real PyTorch GPU Training & Black-Box ONNX Packaging
    auto* grp_train = new QGroupBox("2. Huấn Luyện AI & Đóng Gói Black-Box (.onnx)");
    auto* gt_vl = new QVBoxLayout(grp_train);
    gt_vl->setSpacing(6);

    auto* name_row = new QHBoxLayout;
    name_row->addWidget(new QLabel("Tên Model:"));
    _edit_train_name = new QLineEdit("custom_cad");
    name_row->addWidget(_edit_train_name, 1);
    gt_vl->addLayout(name_row);

    _btn_train_onnx = new QPushButton("🚀 Train AI && Đóng Gói .onnx (GPU)");
    _btn_train_onnx->setStyleSheet(
        "QPushButton { background:#4f46e5; border-color:#818cf8; color:white; min-height:36px; font-size:13px; }"
        "QPushButton:hover { background:#6366f1; }");

    _bar_train = new QProgressBar;
    _bar_train->setRange(0, 100);
    _bar_train->setValue(0);
    _bar_train->hide();

    _lbl_train_metrics = new QLabel("Huấn luyện trực tiếp từ lưới 3D trên GPU (tốn 0 MB ổ cứng) → xuất 1 file .onnx tự chứa.");
    _lbl_train_metrics->setWordWrap(true);
    _lbl_train_metrics->setStyleSheet("color:#94a3b8; font-size:11px;");

    // Progressive Disclosure Drawer for Advanced Training Hyperparameters!
    auto* drawer_tr = new CollapsibleDrawer("Tham số Huấn luyện nâng cao");
    auto* tr_form = new QFormLayout;
    _spin_epochs = new QSpinBox;     _spin_epochs->setRange(1, 200);       _spin_epochs->setValue(20);
    _spin_samples_ep = new QSpinBox; _spin_samples_ep->setRange(256, 9600); _spin_samples_ep->setSingleStep(400); _spin_samples_ep->setValue(2400);
    _spin_batch = new QSpinBox;      _spin_batch->setRange(2, 64);         _spin_batch->setValue(8);
    _spin_lr = new QDoubleSpinBox;   _spin_lr->setDecimals(4); _spin_lr->setRange(0.0001, 0.02); _spin_lr->setSingleStep(0.0005); _spin_lr->setValue(0.0010);
    _chk_skip_train = new QCheckBox("Chỉ đóng gói lại nhanh (dùng Checkpoint sẵn có)");
    auto* btn_clear_cache = new QPushButton("🧹 Xóa Checkpoint && Học Lại Từ Đầu");

    tr_form->addRow("Số Epochs:", _spin_epochs);
    tr_form->addRow("Góc nhìn / Epoch:", _spin_samples_ep);
    tr_form->addRow("Batch Size:", _spin_batch);
    tr_form->addRow("Learning Rate:", _spin_lr);
    drawer_tr->contentLayout()->addLayout(tr_form);
    drawer_tr->contentLayout()->addWidget(_chk_skip_train);
    drawer_tr->contentLayout()->addWidget(btn_clear_cache);

    gt_vl->addWidget(_btn_train_onnx);
    gt_vl->addWidget(_bar_train);
    gt_vl->addWidget(_lbl_train_metrics);
    gt_vl->addWidget(drawer_tr);
    vl->addWidget(grp_train);

    connect(_btn_train_onnx, &QPushButton::clicked, this, &Zero2CADMainWindow::onStartOrCancelTrainingClicked);
    connect(btn_clear_cache, &QPushButton::clicked, this, &Zero2CADMainWindow::onClearCadCacheClicked);

    // Card 3: Compact Verification & Embedded RKNN Row (2 clean buttons!)
    auto* grp_ver = new QGroupBox("3. Kiểm Chuẩn & Nhúng NPU (Orange Pi 5B)");
    auto* gv_hl = new QHBoxLayout(grp_ver);
    auto* btn_bench = new QPushButton("🧪 Oracle && FPFH");
    btn_bench->setToolTip("Chạy kiểm chuẩn hệ tọa độ Oracle (ADD-S) & đối chứng FPFH cổ điển");
    auto* btn_rknn = new QPushButton("📦 Xuất / Giả Lập RKNN...");
    gv_hl->addWidget(btn_bench);
    gv_hl->addWidget(btn_rknn);
    vl->addWidget(grp_ver);

    connect(btn_bench, &QPushButton::clicked, this, &Zero2CADMainWindow::onRunMathBenchmarksClicked);
    connect(btn_rknn, &QPushButton::clicked, this, &Zero2CADMainWindow::onOpenRknnDialogClicked);

    vl->addStretch(1);
    return page;
}

QWidget* Zero2CADMainWindow::buildWorkspaceRun6DoFPage() {
    auto* page = new QWidget;
    auto* vl = new QVBoxLayout(page);
    vl->setContentsMargins(2, 0, 4, 0);
    vl->setSpacing(8);

    // Card 1: Hot-Swappable Self-Contained ONNX Model Selector
    auto* grp_mod = new QGroupBox("1. Model .onnx Đang Kích Hoạt (Đổi Nóng)");
    auto* gm_vl = new QVBoxLayout(grp_mod);
    _list_onnx = new QListWidget;
    _list_onnx->setMaximumHeight(145);
    auto* btn_browse_onnx = new QPushButton("📂 Nạp file .onnx từ thư mục khác...");
    _chk_multi_inst = new QCheckBox("Nhận diện đa vật thể giống nhau (Multi-Instance)");
    _chk_multi_inst->setChecked(false); // Clean single-object lock by default!
    _chk_temporal_smooth = new QCheckBox("Bám mượt thời gian thực (< 12 ms / Deadband)");
    _chk_temporal_smooth->setChecked(true);

    gm_vl->addWidget(_list_onnx);
    gm_vl->addWidget(btn_browse_onnx);
    gm_vl->addWidget(_chk_multi_inst);
    gm_vl->addWidget(_chk_temporal_smooth);
    vl->addWidget(grp_mod);

    connect(_list_onnx, &QListWidget::itemClicked, this, &Zero2CADMainWindow::onOnnxModelListClicked);
    connect(btn_browse_onnx, &QPushButton::clicked, this, &Zero2CADMainWindow::onBrowseExternalOnnxClicked);
    connect(_chk_multi_inst, &QCheckBox::toggled, this, [this](bool en) {
        _scene_mgr.setMultiInstanceEnabled(en);
        if (_paused || _source_kind == SourceKind::StaticRgbd || (_source_kind == SourceKind::BagOrDataset && !_bag_auto_play)) {
            runSynchronousInferenceOnCurrentFrame(true);
        }
    });
    connect(_chk_temporal_smooth, &QCheckBox::toggled, this, [this](bool en) {
        _scene_mgr.setTemporalTrackingEnabled(en);
    });

    // Card 2: Contextual Source Controller (ONLY shows controls for active source!)
    auto* grp_src = new QGroupBox("2. Điều Khiển Nguồn Phát Đang Mở");
    auto* gs_vl = new QVBoxLayout(grp_src);
    _source_ctrl_stack = new QStackedWidget;

    // Subpage 0: Idle / RealSense Live
    auto* sp_live = new QWidget;
    auto* spl_vl = new QVBoxLayout(sp_live);
    spl_vl->setContentsMargins(0, 0, 0, 0);
    auto* lbl_live = new QLabel("Camera chạy bất đồng bộ (Latest-Frame Worker).\nMẹo: Kéo chuột trái trên ảnh để khoanh vùng 2D ROI.");
    lbl_live->setWordWrap(true);
    lbl_live->setStyleSheet("color:#94a3b8; font-size:11px;");
    auto* btn_snap_infer = new QPushButton("🎯 Nhận Diện 1 Phát (Snapshot)");
    spl_vl->addWidget(lbl_live);
    spl_vl->addWidget(btn_snap_infer);
    connect(btn_snap_infer, &QPushButton::clicked, this, [this] { runSynchronousInferenceOnCurrentFrame(true); });

    // Subpage 1: .bag / Dataset Frame-by-Frame Stepper (Restored from TMCAD!)
    auto* sp_bag = new QWidget;
    auto* spb_vl = new QVBoxLayout(sp_bag);
    spb_vl->setContentsMargins(0, 0, 0, 0);
    spb_vl->setSpacing(5);

    _lbl_bag_progress = new QLabel("Frame: 0 / --");
    _lbl_bag_progress->setStyleSheet("font-weight:bold; color:#38bdf8;");
    _slider_bag = new QSlider(Qt::Horizontal);
    _slider_bag->setEnabled(false);

    auto* step_row = new QHBoxLayout;
    auto* btn_bag_first = new QPushButton("⏮ Đầu");
    _btn_bag_auto = new QPushButton("▶ Tự Động");
    _btn_bag_auto->setStyleSheet("QPushButton { background:#0f766e; border-color:#14b8a6; color:white; }");
    auto* btn_bag_next = new QPushButton("⏭ Frame Kế");
    step_row->addWidget(btn_bag_first);
    step_row->addWidget(_btn_bag_auto);
    step_row->addWidget(btn_bag_next);

    _lbl_bag_latency = new QLabel("Độ trễ: Min -- | Avg -- | Max -- ms");
    _lbl_bag_latency->setStyleSheet("color:#94a3b8; font-family:monospace; font-size:11px;");

    spb_vl->addWidget(_lbl_bag_progress);
    spb_vl->addWidget(_slider_bag);
    spb_vl->addLayout(step_row);
    spb_vl->addWidget(_lbl_bag_latency);

    connect(btn_bag_first, &QPushButton::clicked, this, &Zero2CADMainWindow::onBagRestartClicked);
    connect(_btn_bag_auto, &QPushButton::clicked, this, &Zero2CADMainWindow::onBagToggleAutoClicked);
    connect(btn_bag_next, &QPushButton::clicked, this, &Zero2CADMainWindow::onBagStepNextClicked);

    // Subpage 2: MuJoCo 3D Virtual Camera Live Sliders (Restored from TMCAD!)
    auto* sp_mj = new QWidget;
    auto* spm_vl = new QVBoxLayout(sp_mj);
    spm_vl->setContentsMargins(0, 0, 0, 0);
    spm_vl->setSpacing(4);

    auto addMjSlider = [&](const QString& name, int lo, int hi, int val, QSlider*& out_s) {
        auto* row = new QHBoxLayout;
        auto* lbl = new QLabel(name);
        lbl->setFixedWidth(74);
        lbl->setStyleSheet("color:#cbd5e1; font-size:11px;");
        out_s = new QSlider(Qt::Horizontal);
        out_s->setRange(lo, hi);
        out_s->setValue(val);
        connect(out_s, &QSlider::valueChanged, this, &Zero2CADMainWindow::onMuJoCoOrbitSliderChanged);
        row->addWidget(lbl);
        row->addWidget(out_s, 1);
        spm_vl->addLayout(row);
    };
    addMjSlider("Cao Z (cm):", 14, 180, 95, _sl_mj_height);
    addMjSlider("Cự ly (cm):", 35, 250, 65, _sl_mj_dist);
    addMjSlider("Quanh vật:", -180, 180, 0, _sl_mj_azimuth);
    addMjSlider("Dịch ngang:", -60, 60, 0, _sl_mj_panx);
    addMjSlider("Xoay Yaw:", -180, 180, 0, _sl_mj_yaw);
    addMjSlider("Che khuất:", 0, 55, 0, _sl_mj_occ);

    auto* mj_presets = new QHBoxLayout;
    auto* btn_amr = new QPushButton("🤖 AMR 28cm");
    auto* btn_tri = new QPushButton("📐 Tripod 95cm");
    auto* btn_rst = new QPushButton("↺ Reset");
    mj_presets->addWidget(btn_amr);
    mj_presets->addWidget(btn_tri);
    mj_presets->addWidget(btn_rst);
    spm_vl->addLayout(mj_presets);

    _lbl_mj_gt_err = new QLabel("Ground Truth: e_t = --.- mm | e_R = --.-°");
    _lbl_mj_gt_err->setStyleSheet("color:#34d399; font-family:monospace; font-size:11px; font-weight:bold;");
    spm_vl->addWidget(_lbl_mj_gt_err);

    connect(btn_amr, &QPushButton::clicked, this, [this] { _sl_mj_height->setValue(28); });
    connect(btn_tri, &QPushButton::clicked, this, [this] { _sl_mj_height->setValue(95); });
    connect(btn_rst, &QPushButton::clicked, this, [this] {
        _sl_mj_azimuth->setValue(0);
        _sl_mj_panx->setValue(0);
        _sl_mj_yaw->setValue(0);
        _sl_mj_occ->setValue(0);
    });

    // Subpage 3: Static RGB-D Pair
    auto* sp_stat = new QWidget;
    auto* sps_vl = new QVBoxLayout(sp_stat);
    sps_vl->setContentsMargins(0, 0, 0, 0);
    _lbl_static_info = new QLabel("Đang mở cặp ảnh tĩnh RGB-D.");
    _lbl_static_info->setWordWrap(true);
    _lbl_static_info->setStyleSheet("color:#cbd5e1; font-size:11px;");
    auto* btn_change_stat = new QPushButton("🖼 Chọn Cặp Ảnh RGB-D Khác...");
    sps_vl->addWidget(_lbl_static_info);
    sps_vl->addWidget(btn_change_stat);
    connect(btn_change_stat, &QPushButton::clicked, this, &Zero2CADMainWindow::openStaticRgbdDialog);

    _source_ctrl_stack->addWidget(sp_live); // 0
    _source_ctrl_stack->addWidget(sp_bag);  // 1
    _source_ctrl_stack->addWidget(sp_mj);   // 2
    _source_ctrl_stack->addWidget(sp_stat); // 3
    gs_vl->addWidget(_source_ctrl_stack);
    vl->addWidget(grp_src);

    // Card 3: Crisp 6DoF Telemetry & Robot World Navigation Readout
    auto* grp_tel = new QGroupBox("3. Kết Quả 6DoF & Tọa Độ Robot");
    auto* gtl_vl = new QVBoxLayout(grp_tel);
    gtl_vl->setSpacing(5);

    _lbl_pose_summary = new QLabel("⚪ Chờ nguồn hình ảnh...");
    _lbl_pose_summary->setStyleSheet("background:#1e293b; color:#e2e8f0; border-radius:5px; padding:6px 8px; font-weight:bold;");

    _lbl_pose_xyz_rpy = new QLabel("X:   ---.- mm  |  Roll :  ---.-°\nY:   ---.- mm  |  Pitch:  ---.-°\nZ:   ---.- mm  |  Yaw  :  ---.-°");
    _lbl_pose_xyz_rpy->setStyleSheet("background:#080c14; border:1px solid #1e293b; border-radius:6px; padding:8px; font-family:'JetBrains Mono',monospace; font-size:12px; font-weight:bold; color:#38bdf8;");

    _lbl_pose_world = new QLabel("World Nav: Cao --m, Xa --m | Fit: --% | RMSE: --mm");
    _lbl_pose_world->setWordWrap(true);
    _lbl_pose_world->setStyleSheet("color:#94a3b8; font-size:11px;");

    gtl_vl->addWidget(_lbl_pose_summary);
    gtl_vl->addWidget(_lbl_pose_xyz_rpy);
    gtl_vl->addWidget(_lbl_pose_world);
    vl->addWidget(grp_tel);

    vl->addStretch(1);
    return page;
}

QWidget* Zero2CADMainWindow::buildWorkspacePoint2PosePage() {
    auto* page = new QWidget;
    auto* vl = new QVBoxLayout(page);
    vl->setContentsMargins(2, 0, 4, 0);
    vl->setSpacing(8);

    auto* grp_init = new QGroupBox("1. Bám Vật Lạ Tức Thì (Không Cần File CAD)");
    auto* gi_vl = new QVBoxLayout(grp_init);
    auto* guide = new QLabel(
        "Click chuột trái (hoặc Kéo khung) vào bất kỳ vật thể lạ nào trên Video để khóa 6DoF tức thì.\n"
        "• Tự nhớ vị trí khi bị tay che khuất (OCCLUDED_MEMORY).\n"
        "• Có thể bám nhiều vật lạ cùng lúc với vật có sẵn .onnx!");
    guide->setWordWrap(true);
    guide->setStyleSheet("color:#94a3b8; font-size:11px; line-height:1.35;");

    _edit_p2p_name = new QLineEdit("vat_la");
    _chk_p2p_hybrid = new QCheckBox("Chạy song song cùng Model .onnx (Cảnh Hỗn Hợp)");
    _chk_p2p_hybrid->setChecked(true);

    gi_vl->addWidget(guide);
    gi_vl->addWidget(new QLabel("Nhãn cho vật sắp chọn:"));
    gi_vl->addWidget(_edit_p2p_name);
    gi_vl->addWidget(_chk_p2p_hybrid);
    vl->addWidget(grp_init);

    auto* grp_list = new QGroupBox("2. Thực Thể Đang Theo Dõi Trong Cảnh");
    auto* gl_vl = new QVBoxLayout(grp_list);
    _list_p2p_entities = new QListWidget;
    _list_p2p_entities->setMaximumHeight(190);

    auto* btn_export_cad = new QPushButton("💎 Kết Tinh Vật Đang Bám → Sang Bước ② Train AI");
    btn_export_cad->setStyleSheet("QPushButton { background:#059669; border-color:#10b981; color:white; min-height:32px; }");
    auto* btn_clear_p2p = new QPushButton("↺ Xóa Toàn Bộ Vật Lạ Đang Bám");

    gl_vl->addWidget(_list_p2p_entities);
    gl_vl->addWidget(btn_export_cad);
    gl_vl->addWidget(btn_clear_p2p);
    vl->addWidget(grp_list);

    connect(btn_export_cad, &QPushButton::clicked, this, &Zero2CADMainWindow::onExportActiveUnknownToCadClicked);
    connect(btn_clear_p2p, &QPushButton::clicked, this, [this] {
        _scene_mgr.clearModelFreeObjects();
        _list_p2p_entities->clear();
        refreshDisplayViews();
    });

    vl->addStretch(1);
    return page;
}

// ─── Asset Discovery (RealSense, MuJoCo, Static RGB-D, .bag, records/) ─────

void Zero2CADMainWindow::populateSourcesCombo() {
    QSignalBlocker b(_combo_sources);
    _combo_sources->clear();
    _combo_sources->addItem("🔌 Chọn Nguồn Hình Ảnh / Mô Phỏng...", "");
    _combo_sources->addItem("📷 Camera Intel RealSense (Live USB)", "LIVE_REALSENSE");
    _combo_sources->addItem("🎮 Camera Ảo 3D MuJoCo (60 FPS + Ground Truth)", "MUJOCO_SIM");
    _combo_sources->addItem("🖼 Mở Cặp Ảnh Tĩnh RGB + Depth...", "OPEN_STATIC_DIALOG");
    _combo_sources->addItem("🎬 Mở File Video RealSense (.bag)...", "OPEN_BAG_DIALOG");

    const QDir root(resolveProjectRoot());
    QDirIterator bag_it(root.absoluteFilePath("data"), QStringList{"*.bag"},
                        QDir::Files, QDirIterator::Subdirectories | QDirIterator::FollowSymlinks);
    QStringList bags;
    while (bag_it.hasNext()) bags << bag_it.next();
    bags.sort();
    for (const QString& bp : bags) {
        _combo_sources->addItem("🎞 .bag: " + QFileInfo(bp).fileName(), "BAG:" + bp);
    }

    QDir rec_root(root.absoluteFilePath("records"));
    if (rec_root.exists()) {
        for (const QString& sub : rec_root.entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name)) {
            const QString full = rec_root.absoluteFilePath(sub);
            if (QDir(full + "/rgb").exists()) {
                _combo_sources->addItem("📁 Bản ghi: " + sub, "DIR:" + full);
            }
        }
    }
}

void Zero2CADMainWindow::populateOfflineRecordsCombo() {
    if (!_combo_offline_records) return;
    _combo_offline_records->clear();
    const QDir root(resolveProjectRoot());
    for (const QString& base : {root.absoluteFilePath("records"), root.absoluteFilePath("../TMVisionaryViewerApp/records")}) {
        QDir rdir(base);
        if (!rdir.exists()) continue;
        for (const QString& sub : rdir.entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name)) {
            const QString full = rdir.absoluteFilePath(sub);
            if (QDir(full + "/rgb").exists()) {
                _combo_offline_records->addItem("📁 " + sub, full);
            }
        }
    }
}

void Zero2CADMainWindow::populateCadFilesList() {
    _list_cad->clear();
    const QDir cad_root(QDir(resolveProjectRoot()).absoluteFilePath("CAD_DATA"));
    if (!cad_root.exists()) return;

    QDirIterator it(cad_root.absolutePath(), QStringList{"*_mesh.ply", "*.stl", "*.obj"},
                    QDir::Files, QDirIterator::Subdirectories | QDirIterator::FollowSymlinks);
    QStringList paths;
    while (it.hasNext()) paths << it.next();
    paths.sort();

    QSet<QString> seen;
    for (const QString& p : paths) {
        const QFileInfo fi(p);
        if (seen.contains(fi.fileName())) continue;
        seen.insert(fi.fileName());
        auto* item = new QListWidgetItem("🧱 " + fi.fileName());
        item->setData(Qt::UserRole, p);
        item->setToolTip(p);
        _list_cad->addItem(item);
    }
}

void Zero2CADMainWindow::populateOnnxModelsList(const QString& select_path) {
    _list_onnx->clear();
    const QDir root(resolveProjectRoot());
    QSet<QString> seen_names;
    int target_row = 0;

    auto scanDir = [&](const QDir& d) {
        if (!d.exists()) return;
        for (const QFileInfo& fi : d.entryInfoList(QStringList{"*.onnx"}, QDir::Files, QDir::Name)) {
            const QString fn = fi.fileName();
            if (fn.contains("backbone") || fn.contains("npu") || fn.contains("fastsam") || fn.contains("dinov2")) {
                continue;
            }
            const QString base = fi.completeBaseName();
            if (seen_names.contains(base)) continue;
            seen_names.insert(base);
            auto* item = new QListWidgetItem("📦 " + base);
            item->setData(Qt::UserRole, fi.absoluteFilePath());
            item->setToolTip(fi.absoluteFilePath());
            _list_onnx->addItem(item);
            if (!select_path.isEmpty() && fi.canonicalFilePath() == QFileInfo(select_path).canonicalFilePath()) {
                target_row = _list_onnx->count() - 1;
            }
        }
    };
    scanDir(QDir(root.absoluteFilePath("models")));

    if (_list_onnx->count() > 0) {
        _list_onnx->setCurrentRow(target_row);
        loadOnnxModelByPath(_list_onnx->item(target_row)->data(Qt::UserRole).toString());
    }
}

// ─── Workspace Switching ────────────────────────────────────────────────────

void Zero2CADMainWindow::switchWorkspace(int mode_id) {
    _mode = static_cast<WorkspaceMode>(mode_id);
    if (auto* b = _ws_btn_group->button(mode_id)) b->setChecked(true);
    _right_stack->setCurrentIndex(mode_id);
    _viewport_3d->setEraserMode(false);
    if (_btn_vp_eraser) _btn_vp_eraser->setChecked(false);

    if (_mode == ModeScan3D) {
        // Isolate Scan mode strictly from Workspace ③ CAD .onnx overlays & Workspace ② STL files!
        _latest_poses.erase(
            std::remove_if(_latest_poses.begin(), _latest_poses.end(),
                           [](const ObjectPose& p) { return !p.is_model_free; }),
            _latest_poses.end());
        _video_stage->show();
        _viewport_stage->show();
        _chk_vp_heatmap->show();
        _pill_wire->hide();
        _pill_3d_fov->hide();
        _video_canvas->setInteractionMode(SmartVideoCanvas::InteractionMode::SelectObject);
        if (!_scene_mgr.activeModelFreeTracker() && !_scan_has_mesh) {
            _viewport_3d->clearMesh();
            _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::LivePointCloud);
            if (_latest_frame.valid()) {
                _viewport_3d->updatePointCloudFromRgbd(_latest_frame, 2);
                _viewport_3d->autoCenter();
            }
        }
        _center_splitter->setSizes({560, 540});
    } else if (_mode == ModeCadTrain) {
        _video_stage->hide();
        _viewport_stage->show();
        _chk_vp_heatmap->hide();
        _viewport_3d->clearPoseInspectionOverlay();
        _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
        if (!_viewport_3d->hasMesh()) {
            if (!_current_mesh_path.isEmpty() && QFileInfo::exists(_current_mesh_path)) {
                _viewport_3d->loadMeshFile(_current_mesh_path);
            } else if (_list_cad->count() > 0) {
                _list_cad->setCurrentRow(0);
                onCadListClicked(_list_cad->item(0));
            }
        }
    } else if (_mode == ModeRun6DoF) {
        _video_stage->show();
        _chk_vp_heatmap->hide();
        _pill_wire->show();
        _pill_3d_fov->show();
        _viewport_stage->setVisible(_pill_3d_fov->isChecked());
        _video_canvas->setInteractionMode(SmartVideoCanvas::InteractionMode::RoiCrop2D);
        if (_pill_3d_fov->isChecked()) _center_splitter->setSizes({640, 440});
        if (_latest_frame.valid() && (_paused || _source_kind == SourceKind::StaticRgbd || (_source_kind == SourceKind::BagOrDataset && !_bag_auto_play))) {
            runSynchronousInferenceOnCurrentFrame(true);
        }
    } else { // ModePoint2Pose
        _video_stage->show();
        _viewport_stage->show();
        _chk_vp_heatmap->show();
        _pill_wire->setVisible(_chk_p2p_hybrid->isChecked());
        _pill_3d_fov->hide();
        _video_canvas->setInteractionMode(SmartVideoCanvas::InteractionMode::SelectObject);
        _center_splitter->setSizes({600, 480});
    }

    refreshDisplayViews();
}

// ─── Media & Unified Source Handling ────────────────────────────────────────

void Zero2CADMainWindow::onQuickDemoClicked() {
    switchWorkspace(ModeRun6DoF);
    int best_model = 0;
    for (int i = 0; i < _list_onnx->count(); ++i) {
        if (_list_onnx->item(i)->text().contains("Hokori", Qt::CaseInsensitive)) {
            best_model = i;
            break;
        }
    }
    if (_list_onnx->count() > 0) {
        _list_onnx->setCurrentRow(best_model);
        loadOnnxModelByPath(_list_onnx->item(best_model)->data(Qt::UserRole).toString());
    }

    int best_bag = -1;
    for (int i = 0; i < _combo_sources->count(); ++i) {
        const QString spec = _combo_sources->itemData(i).toString();
        if (spec.contains("20261118_104237")) { best_bag = i; break; }
        if (best_bag < 0 && spec.startsWith("BAG:")) best_bag = i;
    }
    if (best_bag >= 0) {
        _combo_sources->setCurrentIndex(best_bag);
        openSourceSpec(_combo_sources->itemData(best_bag).toString());
        // Start auto-stepping in Quick Demo so user immediately sees smooth 6DoF tracking!
        if (!_bag_auto_play) onBagToggleAutoClicked();
    }
}

void Zero2CADMainWindow::onSourceComboActivated(int index) {
    const QString spec = _combo_sources->itemData(index).toString();
    if (spec.isEmpty()) return;
    if (spec == "OPEN_BAG_DIALOG") {
        const QString p = QFileDialog::getOpenFileName(this, "Chọn File RealSense (.bag)", resolveProjectRoot(), "RealSense Bag (*.bag)");
        if (p.isEmpty()) return;
        const QString new_spec = "BAG:" + p;
        _combo_sources->addItem("🎞 .bag: " + QFileInfo(p).fileName(), new_spec);
        _combo_sources->setCurrentIndex(_combo_sources->count() - 1);
        openSourceSpec(new_spec);
    } else if (spec == "OPEN_STATIC_DIALOG") {
        openStaticRgbdDialog();
    } else if (spec == "MUJOCO_SIM") {
        startMuJoCoVirtualSim();
    } else {
        openSourceSpec(spec);
    }
}

bool Zero2CADMainWindow::openSourceSpec(const QString& spec) {
    _stream_timer->stop();
    if (_sensor) _sensor->close();
    _sensor.reset();
    _mujoco_ptr = nullptr;
    _paused = false;
    _bag_auto_play = false;
    _latest_has_gt = false;

    if (spec == "LIVE_REALSENSE") {
        _sensor = std::make_unique<RealSenseLiveSource>(640, 480, 30, true);
        _source_kind = SourceKind::LiveRealSense;
        _video_canvas->setSourceBadge("CAMERA REALSENSE LIVE", QColor(16, 185, 129));
        _source_ctrl_stack->setCurrentIndex(0);
    } else if (spec.startsWith("BAG:")) {
        // Non-looping single-step friendly bag source (identical to TMCAD Bag Stepper!)
        _sensor = std::make_unique<RealSenseBagSource>(spec.mid(4).toStdString(), false, false);
        _source_kind = SourceKind::BagOrDataset;
        _video_canvas->setSourceBadge("FILE .BAG: " + QFileInfo(spec.mid(4)).fileName(), QColor(56, 189, 248));
        _source_ctrl_stack->setCurrentIndex(1);
    } else if (spec.startsWith("DIR:")) {
        _sensor = std::make_unique<FolderDatasetSource>(spec.mid(4).toStdString(), false);
        _source_kind = SourceKind::BagOrDataset;
        _video_canvas->setSourceBadge("BẢN GHI: " + QFileInfo(spec.mid(4)).fileName(), QColor(56, 189, 248));
        _source_ctrl_stack->setCurrentIndex(1);
    } else {
        return false;
    }

    if (!_sensor->open()) {
        QMessageBox::warning(this, "Không mở được nguồn phát",
                             "Không tìm thấy thiết bị RealSense hoặc tệp dữ liệu bị lỗi.");
        _sensor.reset();
        _source_kind = SourceKind::None;
        return false;
    }

    _scene_mgr.resetTrackingState();
    _btn_play_pause->setEnabled(true);
    _btn_play_pause->setText("⏸");
    _btn_record->setEnabled(true);
    _btn_snapshot->setEnabled(true);

    if (_source_kind == SourceKind::BagOrDataset) {
        _bag_frame_idx = 0;
        _bag_lat_sum = 0.0; _bag_lat_min = 9999.0; _bag_lat_max = 0.0; _bag_lat_cnt = 0;
        const int total = std::max(1, _sensor->estimatedTotalFrames());
        _slider_bag->setRange(1, total);
        _slider_bag->setValue(1);
        _btn_bag_auto->setText("▶ Tự Động");
        // In Scan / Point2Pose workspaces, play continuously; in Run6DoF, grab Frame #1 immediately ready for inspection or Auto!
        if (_mode == ModeScan3D || _mode == ModePoint2Pose) {
            _bag_auto_play = true;
            _btn_bag_auto->setText("⏸ Tạm Dừng");
            _stream_timer->start(33);
        } else {
            onBagStepNextClicked();
        }
    } else {
        _stream_timer->start(25);
    }

    appendLog("Đã mở nguồn: " + QString::fromStdString(_sensor->deviceName()));
    return true;
}

bool Zero2CADMainWindow::openStaticRgbdDialog() {
    StaticRgbdPickerDialog dlg(resolveProjectRoot() + "/data", this);
    if (dlg.exec() != QDialog::Accepted) return false;
    if (dlg.rgbPath().isEmpty() || dlg.depthPath().isEmpty()) return false;

    _stream_timer->stop();
    if (_sensor) _sensor->close();
    _mujoco_ptr = nullptr;
    _latest_has_gt = false;

    auto src = std::make_unique<StaticRgbdPairSource>(dlg.rgbPath().toStdString(), dlg.depthPath().toStdString());
    if (!src->open() || !src->grabFrame(_latest_frame)) {
        QMessageBox::warning(this, "Lỗi đọc ảnh", "Không thể đọc cặp ảnh RGB + Depth 16-bit đã chọn.");
        return false;
    }

    _sensor = std::move(src);
    _source_kind = SourceKind::StaticRgbd;
    _source_ctrl_stack->setCurrentIndex(3);
    _lbl_static_info->setText(QString("Ảnh màu: <b>%1</b><br>Độ phân giải: %2x%3")
                                  .arg(QFileInfo(dlg.rgbPath()).fileName())
                                  .arg(_latest_frame.width).arg(_latest_frame.height));
    _video_canvas->setSourceBadge("ẢNH TĨNH RGB-D", QColor(251, 191, 36));
    _btn_snapshot->setEnabled(true);
    _btn_play_pause->setEnabled(false);

    switchWorkspace(ModeRun6DoF);
    runSynchronousInferenceOnCurrentFrame(true);
    return true;
}

QString Zero2CADMainWindow::findMatchingCadMeshForActiveModel() const {
    const QDir root(resolveProjectRoot());
    QString base;
    if (_scene_mgr.hasCadModel()) {
        base = QString::fromStdString(_scene_mgr.cadEstimator().modelName());
    }
    if (!base.isEmpty()) {
        const QStringList cands = {
            root.absoluteFilePath("CAD_DATA/" + base + "/" + base + "_mesh.ply"),
            root.absoluteFilePath("CAD_DATA/" + base + "_mesh.ply"),
            root.absoluteFilePath("CAD_DATA/" + base + "/" + base + ".stl"),
            root.absoluteFilePath("CAD_DATA/" + base + "/" + base + ".obj"),
            root.absoluteFilePath("data/hope_sample/cad_models/" + base + ".obj"),
            root.absoluteFilePath("data/hope_sample/cad_models/" + base + ".ply")
        };
        for (const QString& c : cands) {
            if (QFileInfo::exists(c)) return c;
        }
    }
    return _current_mesh_path;
}

bool Zero2CADMainWindow::startMuJoCoVirtualSim() {
    _stream_timer->stop();
    if (_sensor) _sensor->close();
    _sensor.reset();
    _mujoco_ptr = nullptr;

    const QString cad_mesh = findMatchingCadMeshForActiveModel();
    if (cad_mesh.isEmpty() || !QFileInfo::exists(cad_mesh)) {
        QMessageBox::information(this, "Camera Ảo 3D MuJoCo",
                                 "Chưa tìm thấy tệp lưới CAD tương ứng với model hiện tại.\n"
                                 "Hãy chọn một model có sẵn trong CAD_DATA/ hoặc nạp file CAD ở bước ②.");
        return false;
    }

    auto sim = std::make_unique<MuJoCoSimSource>(848, 480);
    if (!sim->loadTargetMesh(cad_mesh.toStdString()) || !sim->open()) {
        QMessageBox::warning(this, "MuJoCo 3D Simulation",
                             "Không thể khởi tạo Camera Ảo 3D MuJoCo:\n" + QString::fromStdString(sim->lastErrorMessage()));
        return false;
    }

    double h = 0.95, d = 0.65, az = 0.0, px = 0.0;
    sim->getCameraOrbitPose(h, d, az, px);
    {
        QSignalBlocker b1(_sl_mj_height), b2(_sl_mj_dist), b3(_sl_mj_azimuth), b4(_sl_mj_panx), b5(_sl_mj_yaw), b6(_sl_mj_occ);
        _sl_mj_height->setValue(static_cast<int>(std::round(h * 100.0)));
        _sl_mj_dist->setValue(static_cast<int>(std::round(d * 100.0)));
        _sl_mj_azimuth->setValue(0);
        _sl_mj_panx->setValue(0);
        _sl_mj_yaw->setValue(0);
        _sl_mj_occ->setValue(0);
    }

    _mujoco_ptr = sim.get();
    _sensor = std::move(sim);
    _source_kind = SourceKind::MuJoCoSim;
    _paused = false;

    _scene_mgr.resetTrackingState();
    _source_ctrl_stack->setCurrentIndex(2);
    _video_canvas->setSourceBadge("CAMERA ẢO 3D MUJOCO (60 FPS)", QColor(167, 139, 250));
    _btn_play_pause->setEnabled(true);
    _btn_play_pause->setText("⏸");
    _btn_record->setEnabled(true);
    _btn_snapshot->setEnabled(true);

    switchWorkspace(ModeRun6DoF);
    _stream_timer->start(16); // Smooth 60 FPS offscreen render!
    appendLog("🎮 Đã bật Camera Ảo 3D MuJoCo cho: " + QFileInfo(cad_mesh).fileName());
    return true;
}

void Zero2CADMainWindow::onMuJoCoOrbitSliderChanged() {
    if (!_mujoco_ptr || _source_kind != SourceKind::MuJoCoSim) return;
    _mujoco_ptr->setCameraOrbitPose(
        _sl_mj_height->value() / 100.0,
        _sl_mj_dist->value() / 100.0,
        static_cast<double>(_sl_mj_azimuth->value()),
        _sl_mj_panx->value() / 100.0);
    _mujoco_ptr->setTargetRotationRpyDeg(0.0, 0.0, static_cast<double>(_sl_mj_yaw->value()));
    _mujoco_ptr->setOcclusionPercent(static_cast<double>(_sl_mj_occ->value()));
    _scene_mgr.resetTrackingState();
}

void Zero2CADMainWindow::onPlayPauseClicked() {
    if (!_sensor || !_sensor->isOpen()) return;
    if (_source_kind == SourceKind::BagOrDataset) {
        onBagToggleAutoClicked();
        return;
    }
    _paused = !_paused;
    _btn_play_pause->setText(_paused ? "▶" : "⏸");
    refreshDisplayViews();
}

void Zero2CADMainWindow::onRecordToggled() {
    if (_recorder.isRecording()) {
        const int n = _recorder.stop();
        _btn_record->setText("🔴 Quay");
        populateSourcesCombo();
        populateOfflineRecordsCombo();
        appendLog(QString("⏹ Đã lưu %1 frame vào %2").arg(n).arg(QString::fromStdString(_recorder.sessionDir())));
    } else if (_sensor && _sensor->isOpen()) {
        const QString dir = resolveProjectRoot() + "/records/scan_" + QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
        if (_recorder.start(dir.toStdString(), _sensor->intrinsics(), 33, 48)) {
            _btn_record->setText("⏹ Dừng");
            appendLog("🔴 Đang ghi RGB-D vào: " + dir);
        }
    }
}

void Zero2CADMainWindow::onSnapshotClicked() {
    if (!_latest_frame.valid() || _latest_frame.rgb.empty()) return;
    const QString snap_dir = resolveProjectRoot() + "/records/snapshot_" + QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
    QDir().mkpath(snap_dir);

    cv::imwrite((snap_dir + "/color.png").toStdString(), _latest_frame.rgb);
    cv::imwrite((snap_dir + "/depth.png").toStdString(), _latest_frame.depth_z16);

    const auto& intr = _latest_frame.intrinsics;
    QJsonObject obj;
    obj["width"] = intr.width;
    obj["height"] = intr.height;
    obj["fx"] = intr.fx;
    obj["fy"] = intr.fy;
    obj["cx"] = intr.principalX();
    obj["cy"] = intr.principalY();
    obj["depth_scale"] = 1000.0;
    QFile jf(snap_dir + "/intrinsics.json");
    if (jf.open(QIODevice::WriteOnly)) {
        jf.write(QJsonDocument(obj).toJson(QJsonDocument::Indented));
    }
    appendLog("📸 Đã lưu Snapshot (color.png + depth.png + intrinsics.json): " + snap_dir);
}

// ─── Bag / Dataset Stepper Controls ─────────────────────────────────────────

void Zero2CADMainWindow::onBagRestartClicked() {
    if (!_sensor || _source_kind != SourceKind::BagOrDataset) return;
    _stream_timer->stop();
    _bag_auto_play = false;
    _btn_bag_auto->setText("▶ Tự Động");
    _btn_play_pause->setText("▶");
    if (_sensor->restart()) {
        _bag_frame_idx = 0;
        _bag_lat_sum = 0.0; _bag_lat_min = 9999.0; _bag_lat_max = 0.0; _bag_lat_cnt = 0;
        _scene_mgr.resetTrackingState();
        onBagStepNextClicked();
    }
}

void Zero2CADMainWindow::onBagToggleAutoClicked() {
    if (!_sensor || _source_kind != SourceKind::BagOrDataset) return;
    _bag_auto_play = !_bag_auto_play;
    _paused = !_bag_auto_play;
    _btn_bag_auto->setText(_bag_auto_play ? "⏸ Tạm Dừng" : "▶ Tự Động");
    _btn_play_pause->setText(_bag_auto_play ? "⏸" : "▶");
    if (_bag_auto_play) {
        _stream_timer->start(40);
    } else {
        _stream_timer->stop();
        refreshDisplayViews();
    }
}

void Zero2CADMainWindow::onBagStepNextClicked() {
    if (!_sensor || _source_kind != SourceKind::BagOrDataset) return;
    RgbdFrame f;
    if (!_sensor->grabFrame(f) || !f.valid()) {
        _bag_auto_play = false;
        _stream_timer->stop();
        _btn_bag_auto->setText("▶ Chạy Lại");
        appendLog(QString("🎉 Đã duyệt hết %1 frame (Trung bình: %2 ms/frame).")
                      .arg(_bag_frame_idx)
                      .arg(_bag_lat_cnt > 0 ? (_bag_lat_sum / _bag_lat_cnt) : 0.0, 0, 'f', 1));
        return;
    }

    _latest_frame = f;
    ++_bag_frame_idx;
    if (_recorder.isRecording()) _recorder.enqueue(f);

    const int tot = std::max(_bag_frame_idx, _sensor->estimatedTotalFrames());
    _slider_bag->setMaximum(tot);
    _slider_bag->setValue(_bag_frame_idx);
    _lbl_bag_progress->setText(QString("Frame: %1 / %2").arg(_bag_frame_idx).arg(tot));

    runSynchronousInferenceOnCurrentFrame(false);
}

// ─── Async Latest-Frame Inference Worker + Synchronous Execution ────────────

void Zero2CADMainWindow::startInferWorker() {
    if (_infer_thread.joinable()) return;
    _infer_stop = false;
    _infer_has_job = false;
    _infer_thread = std::thread([this] {
        while (true) {
            RgbdFrame job_f;
            cv::Rect job_roi;
            bool run_cad = true;
            {
                std::unique_lock<std::mutex> lk(_infer_mtx);
                _infer_cv.wait(lk, [this] { return _infer_stop || _infer_has_job; });
                if (_infer_stop) break;
                job_f = _infer_job_frame;
                job_roi = _infer_job_roi;
                run_cad = _infer_job_run_cad;
                _infer_has_job = false;
            }
            _infer_busy.store(true);
            const auto t0 = std::chrono::steady_clock::now();
            auto poses = _scene_mgr.processFrame(job_f, run_cad, job_roi, false);
            const double lat_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            QMetaObject::invokeMethod(this, [this, poses = std::move(poses), lat_ms]() mutable {
                _latest_poses = std::move(poses);
                _latest_latency_ms = lat_ms;
                updateTelemetryReadouts(_latest_poses, lat_ms);
                if (_mode == ModeRun6DoF && _pill_3d_fov->isChecked() && _latest_frame.valid()) {
                    _viewport_3d->setPoseInspectionOverlay(
                        _latest_poses, _latest_frame.intrinsics, _scene_mgr.cadEstimator().cadSurfacePts());
                }
                _infer_busy.store(false);
            }, Qt::QueuedConnection);
        }
    });
}

void Zero2CADMainWindow::stopInferWorker() {
    {
        std::lock_guard<std::mutex> lk(_infer_mtx);
        _infer_stop = true;
        _infer_has_job = false;
    }
    _infer_cv.notify_all();
    if (_infer_thread.joinable()) _infer_thread.join();
}

void Zero2CADMainWindow::submitAsyncInference(const RgbdFrame& frame) {
    if (_infer_busy.load()) return; // Latest-frame drop: never queue stale backlog!
    const bool run_cad = (_mode == ModeRun6DoF) || (_mode == ModePoint2Pose && _chk_p2p_hybrid->isChecked());
    const cv::Rect roi = (_mode == ModeRun6DoF)
                             ? _video_canvas->currentRoiImageSpace(frame.rgb.cols, frame.rgb.rows)
                             : cv::Rect();
    {
        std::lock_guard<std::mutex> lk(_infer_mtx);
        _infer_job_frame = frame;
        _infer_job_frame.rgb = frame.rgb.clone();
        _infer_job_frame.depth_z16 = frame.depth_z16.clone();
        _infer_job_roi = roi;
        _infer_job_run_cad = run_cad;
        _infer_has_job = true;
    }
    _infer_cv.notify_one();
}

void Zero2CADMainWindow::runSynchronousInferenceOnCurrentFrame(bool single_shot) {
    if (!_latest_frame.valid()) return;
    const bool run_cad = (_mode == ModeRun6DoF) || (_mode == ModePoint2Pose && _chk_p2p_hybrid->isChecked());
    const cv::Rect roi = (_mode == ModeRun6DoF)
                             ? _video_canvas->currentRoiImageSpace(_latest_frame.rgb.cols, _latest_frame.rgb.rows)
                             : cv::Rect();
    const auto t0 = std::chrono::steady_clock::now();
    _latest_poses = _scene_mgr.processFrame(_latest_frame, run_cad, roi, single_shot);
    _latest_latency_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (_source_kind == SourceKind::BagOrDataset) {
        _bag_lat_sum += _latest_latency_ms;
        _bag_lat_cnt++;
        _bag_lat_min = std::min(_bag_lat_min, _latest_latency_ms);
        _bag_lat_max = std::max(_bag_lat_max, _latest_latency_ms);
        _lbl_bag_latency->setText(QString("Độ trễ: Min %1 | Avg %2 | Max %3 ms")
                                      .arg(_bag_lat_min, 0, 'f', 1)
                                      .arg(_bag_lat_sum / _bag_lat_cnt, 0, 'f', 1)
                                      .arg(_bag_lat_max, 0, 'f', 1));
    }

    if (_mode == ModeRun6DoF && _pill_3d_fov->isChecked()) {
        _viewport_3d->setPoseInspectionOverlay(
            _latest_poses, _latest_frame.intrinsics, _scene_mgr.cadEstimator().cadSurfacePts());
    }
    updateTelemetryReadouts(_latest_poses, _latest_latency_ms);
    refreshDisplayViews();
}

void Zero2CADMainWindow::onStreamTick() {
    if (_paused || !_sensor || !_sensor->isOpen()) return;

    if (_source_kind == SourceKind::BagOrDataset) {
        if (_bag_auto_play) onBagStepNextClicked();
        return;
    }

    RgbdFrame frame;
    if (!_sensor->grabFrame(frame) || !frame.valid()) return;
    _latest_frame = frame;
    ++_tick_count;

    if (_sensor->hasGroundTruthPose()) {
        _latest_has_gt = true;
        _sensor->getGroundTruthPose(_latest_gt_R, _latest_gt_t);
    } else {
        _latest_has_gt = false;
    }

    if (_recorder.isRecording()) _recorder.enqueue(frame);

    // Offload 6DoF inference to Latest-Frame Worker so 60 FPS video/MuJoCo never stutters
    if (_mode != ModeCadTrain) {
        submitAsyncInference(frame);
    }
    refreshDisplayViews();
}

// ─── Rendering & Telemetry Readouts ─────────────────────────────────────────

void Zero2CADMainWindow::refreshDisplayViews() {
    if (!_latest_frame.valid() || _latest_frame.rgb.empty()) return;

    if (_video_stage->isVisible()) {
        _video_canvas->updateSceneView(
            _latest_frame, _latest_poses, _scene_mgr, _paused,
            _latest_has_gt, _latest_gt_R, _latest_gt_t, _latest_latency_ms);

        if (_depth_label->isVisible()) {
            cv::Mat d8, turbo, turbo_rgb;
            _latest_frame.depth_z16.convertTo(d8, CV_8U, 255.0 / 2200.0);
            cv::applyColorMap(d8, turbo, cv::COLORMAP_TURBO);
            turbo.setTo(cv::Scalar(10, 14, 22), _latest_frame.depth_z16 == 0);
            cv::cvtColor(turbo, turbo_rgb, cv::COLOR_BGR2RGB);
            QImage dq(turbo_rgb.data, turbo_rgb.cols, turbo_rgb.rows, static_cast<int>(turbo_rgb.step), QImage::Format_RGB888);
            _depth_label->setPixmap(QPixmap::fromImage(dq).scaled(
                _depth_label->size(), Qt::KeepAspectRatio, Qt::FastTransformation));
        }
    }

    // Update live growing TSDF mesh in Scan / Point2Pose modes
    if ((_mode == ModeScan3D || _mode == ModePoint2Pose) && _viewport_stage->isVisible()) {
        if (auto* ft = _scene_mgr.activeModelFreeTracker()) {
            const int cov = static_cast<int>(std::round(ft->surfaceCoverageRatio() * 100.0f));
            _bar_live_cov->setValue(cov);
            if (ft->state() == ModelFreeState::OCCLUDED_MEMORY) {
                _lbl_live_scan_hint->setText("🟡 Vật đang bị che khuất — đưa vật lại vào khung hình để tự bắt tiếp!");
            } else if (cov >= 75) {
                _lbl_live_scan_hint->setText("🟢 Đã phủ đủ góc nhìn! Có thể bấm [💎 Kết Tinh Thành Mesh CAD].");
            } else {
                _lbl_live_scan_hint->setText(QString("🟢 Đang bám & đắp lưới (%1 góc chuẩn)...").arg(ft->fusedKeyframesCount()));
            }
            if (_tick_count % 5 == 0 || _paused) {
                CanonicalMesh live = ft->extractLiveMesh(_chk_vp_heatmap->isChecked());
                if (!live.empty()) {
                    _viewport_3d->setCanonicalMesh(live, false, ft->fusedKeyframesCount() <= 2);
                }
            }
        } else if (_mode == ModeScan3D && !_viewport_3d->hasMesh() && (_tick_count % 2 == 0)) {
            _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::LivePointCloud);
            _viewport_3d->updatePointCloudFromRgbd(_latest_frame, 3);
        }
    }
}

void Zero2CADMainWindow::updateTelemetryReadouts(const std::vector<ObjectPose>& poses, double latency_ms) {
    // Update Point2Pose entity list if visible
    if (_mode == ModePoint2Pose && _list_p2p_entities) {
        _list_p2p_entities->clear();
        for (const auto& p : poses) {
            if (!p.valid) continue;
            const QString kind = p.is_model_free ? "⚡ Vật Lạ" : "📦 CAD-ONNX";
            const QString st = (p.method.find("OCCLUDED") != std::string::npos) ? " [CHE KHUẤT]" : "";
            _list_p2p_entities->addItem(
                QString("%1 %2%3 • Z=%4m | Yaw=%5°")
                    .arg(kind)
                    .arg(QString::fromStdString(p.model_name))
                    .arg(st)
                    .arg(p.t[2], 0, 'f', 2)
                    .arg(p.yaw_deg, 0, 'f', 1));
        }
    }

    const int d_pts = _scene_mgr.cadEstimator().lastValidDepthPts();
    if (poses.empty() || !poses.front().valid) {
        _lbl_pose_summary->setStyleSheet("background:#3f1d2e; color:#fbcfe8; border-radius:5px; padding:6px 8px; font-weight:bold;");
        _lbl_pose_summary->setText(QString("🔍 Đang quét tìm vật thể (%1 điểm Depth)").arg(d_pts));
        return;
    }

    const auto& p = poses.front();
    _lbl_pose_summary->setStyleSheet("background:#064e3b; color:#a7f3d0; border-radius:5px; padding:6px 8px; font-weight:bold;");
    _lbl_pose_summary->setText(QString("🟢 Khóa %1 vật  •  Fit %2%  •  %3 ms")
                                   .arg(poses.size())
                                   .arg(p.confidence * 100.0f, 0, 'f', 0)
                                   .arg(latency_ms, 0, 'f', 1));

    _lbl_pose_xyz_rpy->setText(
        QString("X: %1 mm  |  Roll : %4°\nY: %2 mm  |  Pitch: %5°\nZ: %3 mm  |  Yaw  : %6°")
            .arg(p.t[0] * 1000.0, 7, 'f', 1)
            .arg(p.t[1] * 1000.0, 7, 'f', 1)
            .arg(p.t[2] * 1000.0, 7, 'f', 1)
            .arg(p.roll_deg, 6, 'f', 1)
            .arg(p.pitch_deg, 6, 'f', 1)
            .arg(p.yaw_deg, 6, 'f', 1));

    // Robot World Navigation coordinates (T_wc = T_cw^-1)
    const cv::Matx33d Rt = p.R.t();
    const cv::Vec3d cam_w = -(Rt * p.t);
    const double h_m = cam_w[2];
    const double dist_m = std::hypot(cam_w[0], cam_w[1]);
    const double az_deg = std::atan2(-cam_w[1], -cam_w[0]) * 180.0 / kPi;
    _lbl_pose_world->setText(
        QString("World Nav: Cao %1m, Xa %2m, Az %3°  |  RMSE: %4 mm")
            .arg(h_m, 0, 'f', 2).arg(dist_m, 0, 'f', 2).arg(az_deg, 0, 'f', 1)
            .arg(p.rmse_m * 1000.0, 0, 'f', 2));

    // Live Ground-Truth comparison when MuJoCo Virtual Camera is running!
    if (_latest_has_gt && !p.is_model_free) {
        const double et_mm = cv::norm(p.t - _latest_gt_t) * 1000.0;
        const cv::Matx33d Rd = p.R * _latest_gt_R.t();
        const double tr_c = std::clamp((Rd(0, 0) + Rd(1, 1) + Rd(2, 2) - 1.0) * 0.5, -1.0, 1.0);
        const double er_deg = std::acos(tr_c) * 180.0 / kPi;
        _lbl_mj_gt_err->setText(QString("Ground Truth: e_t = %1 mm | e_R = %2°")
                                    .arg(et_mm, 0, 'f', 2).arg(er_deg, 0, 'f', 2));
    }
}

// ─── Canvas Interactions (Point2Pose Click/Box & 2D ROI Crop) ───────────────

void Zero2CADMainWindow::onCanvasPointClicked(int u, int v) {
    if (!_latest_frame.valid()) return;
    if (_mode == ModeScan3D) _scene_mgr.clearModelFreeObjects();
    const QString raw_name = (_mode == ModeScan3D) ? _edit_live_scan_name->text() : _edit_p2p_name->text();
    const std::string label = raw_name.trimmed().isEmpty() ? "vat_la" : raw_name.trimmed().toStdString();

    const int id = _scene_mgr.spawnModelFreeFromClick(_latest_frame, cv::Point(u, v), label);
    if (id > 0) {
        runSynchronousInferenceOnCurrentFrame(false);
        if (auto* ft = _scene_mgr.activeModelFreeTracker()) {
            CanonicalMesh m = ft->extractLiveMesh(_chk_vp_heatmap->isChecked());
            if (!m.empty()) {
                _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
                _viewport_3d->setCanonicalMesh(m, true, true);
            }
        }
        appendLog(QString("🎯 Đã bắt dính vật thể '%1' (#%2) tại (%3, %4).").arg(QString::fromStdString(label)).arg(id).arg(u).arg(v));
    } else if (_mode == ModeScan3D) {
        _lbl_live_scan_hint->setText("⚠ Điểm vừa bấm thiếu dữ liệu chiều sâu — hãy bấm vào phần thân rõ hơn!");
    }
}

void Zero2CADMainWindow::onCanvasBoxSelected(const QRect& img_rect) {
    if (!_latest_frame.valid()) return;
    if (_mode == ModeScan3D) _scene_mgr.clearModelFreeObjects();
    const QString raw_name = (_mode == ModeScan3D) ? _edit_live_scan_name->text() : _edit_p2p_name->text();
    const std::string label = raw_name.trimmed().isEmpty() ? "vat_la" : raw_name.trimmed().toStdString();

    const cv::Rect box(img_rect.x(), img_rect.y(), img_rect.width(), img_rect.height());
    const int id = _scene_mgr.spawnModelFreeFromBox(_latest_frame, box, label);
    if (id > 0) {
        runSynchronousInferenceOnCurrentFrame(false);
        if (auto* ft = _scene_mgr.activeModelFreeTracker()) {
            CanonicalMesh m = ft->extractLiveMesh(_chk_vp_heatmap->isChecked());
            if (!m.empty()) {
                _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
                _viewport_3d->setCanonicalMesh(m, true, true);
            }
        }
        appendLog(QString("🎯 Đã khoanh vùng vật thể '%1' (#%2).").arg(QString::fromStdString(label)).arg(id));
    }
}

void Zero2CADMainWindow::onCanvasRoiChanged(bool active) {
    _btn_clear_roi->setVisible(active);
    _scene_mgr.resetTrackingState();
    if (_paused || _source_kind == SourceKind::StaticRgbd || (_source_kind == SourceKind::BagOrDataset && !_bag_auto_play)) {
        runSynchronousInferenceOnCurrentFrame(true);
    }
}

// ─── Workspace ① Actions: Live Scan, Offline SfM & 6-Step Postprocess ───────

void Zero2CADMainWindow::onFinishLiveScanClicked() {
    auto* ft = _scene_mgr.activeModelFreeTracker();
    if (!ft) {
        QMessageBox::information(this, "Chưa chọn vật", "Hãy Click hoặc Kéo khung quanh vật trên màn hình Video trước!");
        return;
    }
    CanonicalMesh cad = ft->crystallizeToCanonicalMesh();
    if (cad.empty()) {
        QMessageBox::warning(this, "Chưa đủ góc nhìn", "Hãy xoay vật thêm vài góc nhìn trước khi kết tinh!");
        return;
    }
    const QString name = _edit_live_scan_name->text().trimmed().isEmpty() ? "vat_quet_moi" : _edit_live_scan_name->text().trimmed();
    const QString dir = resolveProjectRoot() + "/CAD_DATA/" + name;
    QDir().mkpath(dir);
    const QString ply = dir + "/" + name + "_mesh.ply";
    cad.saveBinaryPly(ply.toStdString());

    _current_mesh_path = ply;
    _scan_has_mesh = true;
    _edit_train_name->setText(name);
    populateCadFilesList();
    _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
    _viewport_3d->setCanonicalMesh(cad, true, true);
    appendLog("💎 Đã kết tinh lưới 3D vào: " + ply);
}

void Zero2CADMainWindow::onRunOfflineReconstructClicked() {
    if (_offline_recon_proc && _offline_recon_proc->state() != QProcess::NotRunning) {
        _offline_recon_proc->kill();
        _btn_offline_run->setText("🚀 Dựng Mesh Độ Chính Xác Cao");
        _bar_offline_prog->hide();
        appendLog("⏹ Đã hủy tiến trình dựng Mesh Offline.");
        return;
    }

    const QString rec_dir = _combo_offline_records->currentData().toString();
    if (rec_dir.isEmpty() || !QDir(rec_dir).exists()) {
        QMessageBox::information(this, "Chưa có bản ghi", "Hãy quay một Dataset (🔴 Quay) hoặc chọn thư mục records/ trước!");
        return;
    }

    const QString script = resolveProjectRoot() + "/python/reconstruction/slam_object_builder.py";
    const QString mode = _combo_offline_mode->currentData().toString();
    QStringList args = {script, rec_dir};
    const QString prompt = _edit_offline_prompt->text().trimmed();
    if (!prompt.isEmpty()) args << "--prompt" << prompt;
    if (mode == "turntable") {
        args << "--manual-turntable";
    } else {
        args << "--pose-backend" << "sfm";
    }
    args << "--depth-refiner" << (_chk_offline_promptda->isChecked() ? "promptda" : "none");

    _offline_recon_proc = new QProcess(this);
    _offline_recon_proc->setProcessChannelMode(QProcess::MergedChannels);
    _btn_offline_run->setText("⏹ Dừng Tiến Trình Dựng Mesh");
    _bar_offline_prog->setRange(0, 0);
    _bar_offline_prog->show();

    connect(_offline_recon_proc, &QProcess::readyReadStandardOutput, this, [this] {
        const QString out = QString::fromUtf8(_offline_recon_proc->readAllStandardOutput());
        for (const QString& line : out.split('\n', Qt::SkipEmptyParts)) appendLog("[SfM] " + line.trimmed());
    });
    connect(_offline_recon_proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this, rec_dir](int code, QProcess::ExitStatus) {
                _btn_offline_run->setText("🚀 Dựng Mesh Độ Chính Xác Cao");
                _bar_offline_prog->hide();
                const QString out_ply = rec_dir + "/reconstruction/mesh.ply";
                if (code == 0 && QFileInfo::exists(out_ply)) {
                    _current_mesh_path = out_ply;
                    _scan_has_mesh = true;
                    _viewport_3d->loadMeshFile(out_ply);
                    appendLog("🎉 Dựng Mesh Offline hoàn tất: " + out_ply);
                } else if (code != 0) {
                    appendLog("⚠ Dựng Mesh Offline kết thúc với mã " + QString::number(code) + " (mở Nhật ký để xem chi tiết).");
                }
                _offline_recon_proc->deleteLater();
                _offline_recon_proc = nullptr;
            });

    appendLog("🚀 Khởi chạy Pipeline Dựng Mesh Offline v2.0 trên: " + rec_dir);
    _offline_recon_proc->start(resolvePythonBin(), args);
}

void Zero2CADMainWindow::onRunCadPostprocessClicked() {
    if (!_viewport_3d->hasMesh()) {
        QMessageBox::information(this, "Chưa có Mesh", "Hãy mở hoặc quét một Mesh 3D trước!");
        return;
    }
    if (_current_mesh_path.isEmpty()) {
        _current_mesh_path = resolveProjectRoot() + "/CAD_DATA/temp_scan_mesh.ply";
    }
    _viewport_3d->savePlyFile(_current_mesh_path);
    const QFileInfo fi(_current_mesh_path);
    const QString out_ply = fi.absolutePath() + "/" + fi.completeBaseName() + "_cad.ply";
    const QString script = resolveProjectRoot() + "/python/cad_postprocess/mesh_postprocess.py";

    QStringList args = {script, _current_mesh_path, "-o", out_ply};
    args << "--bilateral-iters" << (_chk_pp_bilateral->isChecked() ? "5" : "0");
    if (!_chk_pp_fill_holes->isChecked()) args << "--no-fill-holes";
    if (!_chk_pp_cap_base->isChecked())   args << "--no-cap-base";
    if (_chk_pp_solidify->isChecked())    args << "--solidify-mm" << "3.0";
    if (_chk_pp_sharpen->isChecked())     args << "--snap-planar-edges";
    if (_chk_pp_align_mm->isChecked())    args << "--align-cad" << "--export-mm";

    _btn_postprocess_cad->setEnabled(false);
    _btn_postprocess_cad->setText("⏳ Đang chuẩn hóa hình học CAD...");
    auto* proc = new QProcess(this);
    proc->setProcessChannelMode(QProcess::MergedChannels);
    connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this, proc, out_ply](int code, QProcess::ExitStatus) {
                _btn_postprocess_cad->setEnabled(true);
                _btn_postprocess_cad->setText("✨ Làm Mịn && Sắc Cạnh Chuẩn CAD");
                if (code == 0 && QFileInfo::exists(out_ply)) {
                    _current_mesh_path = out_ply;
                    _scan_has_mesh = true;
                    _viewport_3d->loadMeshFile(out_ply);
                    appendLog("✨ Đã chuẩn hóa hình học Mesh → CAD thành công: " + out_ply);
                } else {
                    appendLog("⚠ Lỗi hậu xử lý Mesh: " + QString::fromUtf8(proc->readAllStandardOutput()));
                }
                proc->deleteLater();
            });
    proc->start(resolvePythonBin(), args);
}

// ─── Workspace ② Actions: CAD Prep, Real GPU Training, Benchmarks & RKNN ────

void Zero2CADMainWindow::onCadListClicked(QListWidgetItem* item) {
    if (!item) return;
    const QString path = item->data(Qt::UserRole).toString();
    if (QFileInfo::exists(path) && _viewport_3d->loadMeshFile(path)) {
        _current_mesh_path = path;
        _scan_has_mesh = false;
        _btn_region_colors->blockSignals(true);
        _btn_region_colors->setChecked(false);
        _btn_region_colors->blockSignals(false);
        QString base = QFileInfo(path).completeBaseName();
        base.remove("_mesh");
        base.remove("_cad");
        _edit_train_name->setText(base);
    }
}

void Zero2CADMainWindow::onOpenExternalMeshClicked() {
    const QString p = QFileDialog::getOpenFileName(
        this, "Mở Tệp Lưới 3D (.stl / .ply / .obj)", resolveProjectRoot(), "3D Mesh (*.stl *.STL *.ply *.PLY *.obj *.OBJ)");
    if (!p.isEmpty() && _viewport_3d->loadMeshFile(p)) {
        _current_mesh_path = p;
        QString base = QFileInfo(p).completeBaseName();
        base.remove("_mesh");
        _edit_train_name->setText(base);
    }
}

void Zero2CADMainWindow::onToggleRegionColorsClicked(bool checked) {
    const int n_reg = _viewport_3d->setDihedralRegionColoring(checked);
    if (checked && n_reg > 0) {
        appendLog(QString("🎨 Đã phân đoạn & tô màu %1 vùng phẳng nhị diện (Dihedral Regions).").arg(n_reg));
    }
}

void Zero2CADMainWindow::onOpenOrientationSymmetryDialog() {
    if (!_viewport_3d->hasMesh()) {
        QMessageBox::information(this, "Chưa chọn CAD", "Hãy chọn một mô hình CAD ở danh sách trước!");
        return;
    }
    const QString name = _edit_train_name->text().trimmed().isEmpty() ? "custom_cad" : _edit_train_name->text().trimmed();
    CadOrientationSymmetryDialog dlg(name, _selected_symmetry == "preserve" ? "None" : _selected_symmetry, this);
    if (dlg.exec() != QDialog::Accepted) return;

    _selected_symmetry = dlg.selectedSymmetry();
    if (std::abs(dlg.rollDeg()) > 0.01 || std::abs(dlg.pitchDeg()) > 0.01 || std::abs(dlg.yawDeg()) > 0.01) {
        _viewport_3d->applyEulerRotationDeg(dlg.rollDeg(), dlg.pitchDeg(), dlg.yawDeg());
    }

    const QString out_dir = resolveProjectRoot() + "/CAD_DATA/" + name;
    QDir().mkpath(out_dir);
    const QString ply = out_dir + "/" + name + "_mesh.ply";
    _viewport_3d->savePlyFile(ply);
    _current_mesh_path = ply;
    appendLog(QString("⚙ Đã lưu hướng gốc CAD & nhóm đối xứng '%1' cho %2.").arg(_selected_symmetry, name));
}

void Zero2CADMainWindow::onStartOrCancelTrainingClicked() {
    if (_train_proc && _train_proc->state() != QProcess::NotRunning) {
        _train_proc->kill();
        _btn_train_onnx->setText("🚀 Train AI && Đóng Gói .onnx (GPU)");
        _bar_train->hide();
        _lbl_train_metrics->setText("⏹ Đã hủy tiến trình huấn luyện.");
        appendLog("⏹ Đã hủy huấn luyện AI.");
        return;
    }

    if (!_viewport_3d->hasMesh()) {
        QMessageBox::information(this, "Chưa có CAD", "Hãy chọn hoặc mở một tệp CAD ở danh sách trên trước!");
        return;
    }

    QString name = _edit_train_name->text().trimmed();
    if (name.isEmpty()) name = "custom_cad";
    const QString out_dir = resolveProjectRoot() + "/CAD_DATA/" + name;
    QDir().mkpath(out_dir);
    const QString saved_ply = out_dir + "/" + name + "_mesh.ply";
    _viewport_3d->savePlyFile(saved_ply);
    _current_mesh_path = saved_ply;

    const QString script = resolveProjectRoot() + "/python/packaging/one_click_cad_to_onnx.py";
    const QString expected_onnx = resolveProjectRoot() + "/models/" + name + ".onnx";

    QStringList args = {
        script,
        "--mesh", saved_ply,
        "--name", name,
        "--epochs", QString::number(_spin_epochs->value()),
        "--samples-per-epoch", QString::number(_spin_samples_ep->value()),
        "--batch-size", QString::number(_spin_batch->value()),
        "--lr", QString::number(_spin_lr->value(), 'f', 4),
        "--symmetry", _selected_symmetry
    };
    if (_chk_skip_train->isChecked()) args << "--skip-train";

    _train_proc = new QProcess(this);
    _train_proc->setProcessChannelMode(QProcess::MergedChannels);
    _btn_train_onnx->setText("⏹ Hủy Huấn Luyện");
    _bar_train->setValue(5);
    _bar_train->show();

    connect(_train_proc, &QProcess::readyReadStandardOutput, this, [this] {
        const QString out = QString::fromUtf8(_train_proc->readAllStandardOutput());
        QRegularExpression re("\\[PROGRESS\\s+(\\d+)\\]\\s*(.*)");
        for (const QString& raw : out.split('\n', Qt::SkipEmptyParts)) {
            const QString line = raw.trimmed();
            const auto m = re.match(line);
            if (m.hasMatch()) {
                _bar_train->setValue(m.captured(1).toInt());
                _lbl_train_metrics->setText(m.captured(2));
            }
            appendLog(line);
        }
    });

    connect(_train_proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this, expected_onnx, name](int code, QProcess::ExitStatus) {
                _btn_train_onnx->setText("🚀 Train AI && Đóng Gói .onnx (GPU)");
                if (code == 0 && QFileInfo::exists(expected_onnx)) {
                    _bar_train->setValue(100);
                    _lbl_train_metrics->setText("✅ Hoàn tất! Đã tạo & nạp nóng models/" + name + ".onnx");
                    populateCadFilesList();
                    populateOnnxModelsList(expected_onnx);
                    const auto ans = QMessageBox::question(
                        this, "Huấn Luyện & Đóng Gói Thành Công!",
                        QString("Đã huấn luyện xong mạng 6DoF và xuất '%1.onnx'!\n"
                                "Chuyển sang phân hệ ③ Nhận Diện 6DoF để chạy thử ngay?").arg(name),
                        QMessageBox::Yes | QMessageBox::No);
                    if (ans == QMessageBox::Yes) switchWorkspace(ModeRun6DoF);
                } else if (code != 0) {
                    _lbl_train_metrics->setText("⚠ Huấn luyện dừng sớm (mở Nhật ký ở góc dưới trái để xem chi tiết).");
                }
                _train_proc->deleteLater();
                _train_proc = nullptr;
            });

    appendLog(QString("🚀 Bắt đầu Huấn luyện AI 6DoF cho '%1' (%2 epochs)...").arg(name).arg(_spin_epochs->value()));
    _train_proc->start(resolvePythonBin(), args);
}

void Zero2CADMainWindow::onClearCadCacheClicked() {
    const QString name = _edit_train_name->text().trimmed();
    if (name.isEmpty()) return;
    QDir(resolveProjectRoot() + "/checkpoints/" + name).removeRecursively();
    QDir(resolveProjectRoot() + "/deploy_orange_pi_5b/" + name).removeRecursively();
    appendLog("🧹 Đã xóa sạch Checkpoint & Cache của: " + name);
    _lbl_train_metrics->setText("Đã xóa Checkpoint cũ — lần Train tới sẽ học mới từ đầu.");
}

void Zero2CADMainWindow::onRunMathBenchmarksClicked() {
    if (!_viewport_3d->hasMesh()) {
        QMessageBox::information(this, "Chưa có CAD", "Hãy chọn một mô hình CAD trước!");
        return;
    }
    const QString name = _edit_train_name->text().trimmed().isEmpty() ? "custom_cad" : _edit_train_name->text().trimmed();
    const QString out_dir = resolveProjectRoot() + "/CAD_DATA/" + name;
    QDir().mkpath(out_dir);
    const QString ply = out_dir + "/" + name + "_mesh.ply";
    _viewport_3d->savePlyFile(ply);
    const QString sym = out_dir + "/" + name + "_symmetry.json";

    _btn_toggle_log->setChecked(true);
    appendLog("🧪 Đang chạy Oracle Sanity Check (ADD-S) & Benchmark FPFH cổ điển cho " + name + "...");
    auto* proc = new QProcess(this);
    proc->setProcessChannelMode(QProcess::MergedChannels);
    connect(proc, &QProcess::readyReadStandardOutput, this, [this, proc] {
        for (const QString& l : QString::fromUtf8(proc->readAllStandardOutput()).split('\n', Qt::SkipEmptyParts)) {
            appendLog(l.trimmed());
        }
    });
    connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), proc, &QObject::deleteLater);
    proc->start(resolvePythonBin(), {resolveProjectRoot() + "/python/training/verify_cad_benchmarks.py",
                                     "--mesh", ply, "--cad-name", name, "--sym-json", sym});
}

void Zero2CADMainWindow::onOpenRknnDialogClicked() {
    RknnExportSimDialog dlg(resolveProjectRoot(), resolvePythonBin(), _edit_train_name->text().trimmed(), this);
    dlg.exec();
}

// ─── Workspace ③ & ④ Actions: ONNX Hot-Swap & Point2Pose Export ─────────────

void Zero2CADMainWindow::onOnnxModelListClicked(QListWidgetItem* item) {
    if (!item) return;
    loadOnnxModelByPath(item->data(Qt::UserRole).toString());
}

void Zero2CADMainWindow::onBrowseExternalOnnxClicked() {
    const QString p = QFileDialog::getOpenFileName(
        this, "Chọn File Model Black-Box (.onnx)", resolveProjectRoot() + "/models", "ONNX (*.onnx)");
    if (!p.isEmpty()) {
        populateOnnxModelsList(p);
        loadOnnxModelByPath(p);
    }
}

bool Zero2CADMainWindow::loadOnnxModelByPath(const QString& path) {
    if (path.isEmpty() || !QFileInfo::exists(path)) return false;
    if (!_scene_mgr.loadCadModelOnnx(path.toStdString(),
                                     _chk_multi_inst->isChecked(),
                                     _chk_temporal_smooth->isChecked())) {
        return false;
    }

    appendLog(QString("📦 Đã nạp nóng Model: %1 (Đường chéo %2 mm)")
                  .arg(QString::fromStdString(_scene_mgr.cadEstimator().modelName()))
                  .arg(_scene_mgr.cadEstimator().realBoundingDiagM() * 1000.0, 0, 'f', 1));

    // If MuJoCo Virtual 3D Sim is currently active, hot-swap the simulated 3D CAD object too!
    if (_source_kind == SourceKind::MuJoCoSim && _mujoco_ptr) {
        const QString cad_mesh = findMatchingCadMeshForActiveModel();
        if (!cad_mesh.isEmpty() && QFileInfo::exists(cad_mesh)) {
            _mujoco_ptr->loadTargetMesh(cad_mesh.toStdString());
        }
    } else if (_paused || _source_kind == SourceKind::StaticRgbd || (_source_kind == SourceKind::BagOrDataset && !_bag_auto_play)) {
        runSynchronousInferenceOnCurrentFrame(true);
    }
    return true;
}

void Zero2CADMainWindow::onExportActiveUnknownToCadClicked() {
    auto* ft = _scene_mgr.activeModelFreeTracker();
    if (!ft) {
        QMessageBox::information(this, "Chưa có vật lạ", "Hãy Click hoặc Kéo khung chọn một vật lạ trên Video trước!");
        return;
    }
    CanonicalMesh cad = ft->crystallizeToCanonicalMesh();
    if (cad.empty()) {
        QMessageBox::warning(this, "Chưa đủ góc nhìn", "Hãy di chuyển hoặc xoay vật thêm vài góc trước khi kết tinh!");
        return;
    }
    const QString name = _edit_p2p_name->text().trimmed().isEmpty() ? "vat_la_moi" : _edit_p2p_name->text().trimmed();
    const QString dir = resolveProjectRoot() + "/CAD_DATA/" + name;
    QDir().mkpath(dir);
    const QString ply = dir + "/" + name + "_mesh.ply";
    cad.saveBinaryPly(ply.toStdString());

    _current_mesh_path = ply;
    _scan_has_mesh = true;
    _edit_train_name->setText(name);
    populateCadFilesList();
    _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
    _viewport_3d->setCanonicalMesh(cad, true, true);
    switchWorkspace(ModeCadTrain);
    appendLog("💎 Đã chuyển vật lạ vừa theo dõi sang Bước ② Chuẩn Bị & Train AI: " + ply);
}

void Zero2CADMainWindow::appendLog(const QString& msg) {
    const QString ts = QDateTime::currentDateTime().toString("HH:mm:ss");
    if (_log_console) _log_console->appendPlainText(QString("[%1] %2").arg(ts, msg));
    if (_lbl_footer) _lbl_footer->setText(msg);
}

} // namespace z2c
