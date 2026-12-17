#include "Zero2CADMainWindow.h"

#include <QAction>
#include <QApplication>
#include <QDateTime>
#include <QDesktopServices>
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
#include <QJsonArray>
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
#include <QUrl>
#include <QVBoxLayout>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cmath>
#include <fstream>

namespace z2c {

namespace {
constexpr double kPi = 3.14159265358979323846;

void readSmartReportQuality(const QString& report_json_path,
                            QString& out_status,
                            QString& out_reasons,
                            QString* out_provenance = nullptr) {
    out_status.clear();
    out_reasons.clear();
    if (out_provenance) out_provenance->clear();
    QFile f(report_json_path);
    if (!f.open(QIODevice::ReadOnly)) return;
    const QJsonDocument doc = QJsonDocument::fromJson(f.readAll());
    if (!doc.isObject()) return;
    const QJsonObject obj = doc.object();
    out_status = obj.value("quality_status").toString();
    const QJsonArray reasons = obj.value("quality_reasons").toArray();
    QStringList list;
    for (const QJsonValue& v : reasons) {
        if (v.isString()) list << v.toString();
    }
    out_reasons = list.join(", ");

    if (out_provenance) {
        const QString basis = obj.value("completion_basis").toString();
        const QJsonValue obs_v = obj.value("observed_surface_ratio");
        const QJsonValue inf_v = obj.value("inferred_surface_ratio");
        if (!basis.isEmpty() && obs_v.isDouble()) {
            const double obs_pct = obs_v.toDouble() * 100.0;
            const double inf_pct = inf_v.isDouble() ? (inf_v.toDouble() * 100.0) : std::max(0.0, 100.0 - obs_pct);
            if (basis == "empirical") {
                *out_provenance = QString("Thực nghiệm TSDF (đo trực tiếp %1%, suy diễn %2%)")
                                      .arg(obs_pct, 0, 'f', 1).arg(inf_pct, 0, 'f', 1);
            } else if (basis == "prior_assisted") {
                *out_provenance = QString("Hỗ trợ tiên nghiệm hình học (đo trực tiếp %1%, suy diễn %2%)")
                                      .arg(obs_pct, 0, 'f', 1).arg(inf_pct, 0, 'f', 1);
            } else if (basis == "underconstrained_prior") {
                *out_provenance = QString("Tiên nghiệm đơn lượt (đo trực tiếp %1%, suy diễn %2%)")
                                      .arg(obs_pct, 0, 'f', 1).arg(inf_pct, 0, 'f', 1);
            } else if (basis == "open_surface") {
                *out_provenance = QString("Bề mặt hở (đo trực tiếp %1%)").arg(obs_pct, 0, 'f', 1);
            }
        }
    }
}

void fillEulerDeg(ObjectPose& p) {
    const double sy = std::sqrt(p.R(0, 0) * p.R(0, 0) + p.R(1, 0) * p.R(1, 0));
    constexpr double r2d = 180.0 / kPi;
    if (sy > 1e-6) {
        p.roll_deg  = std::atan2(p.R(2, 1), p.R(2, 2)) * r2d;
        p.pitch_deg = std::atan2(-p.R(2, 0), sy) * r2d;
        p.yaw_deg   = std::atan2(p.R(1, 0), p.R(0, 0)) * r2d;
    } else {
        p.roll_deg  = std::atan2(-p.R(1, 2), p.R(1, 1)) * r2d;
        p.pitch_deg = std::atan2(-p.R(2, 0), sy) * r2d;
        p.yaw_deg   = 0.0;
    }
}

QString sanitizeScanName(const QString& raw, const QString& fallback = "vat_quet_moi") {
    QString s = raw.trimmed();
    s.replace(QRegularExpression("[^A-Za-z0-9_.-]+"), "_");
    s.remove(QRegularExpression("^_+|_+$"));
    return s.isEmpty() ? fallback : s;
}
} // namespace

Zero2CADMainWindow::Zero2CADMainWindow(QWidget* parent) : QMainWindow(parent) {
    setWindowTitle("Zero2CAD Studio v2.0 — Quét 3D • Train AI • Nhận Diện 6DoF • Point2Pose");
    resize(1500, 910);

    setupUi();
    ensureOutputDirectories();
    startInferWorker();

    populateSourcesCombo();
    populateOfflineRecordsCombo();
    populateOfflineMeshesList();
    populateCadFilesList();
    populateOnnxModelsList();

    _stream_timer = new QTimer(this);
    _stream_timer->setInterval(25);
    connect(_stream_timer, &QTimer::timeout, this, &Zero2CADMainWindow::onStreamTick);

    new QShortcut(QKeySequence(Qt::Key_Space), this, SLOT(onPlayPauseClicked()));
    new QShortcut(QKeySequence(Qt::Key_Escape), this, SLOT(closeActiveSource()));
    new QShortcut(QKeySequence::Undo, this, [this] {
        if (_viewport_3d && _viewport_stage->isVisible()) _viewport_3d->undo();
    });

    switchWorkspace(ModeScan3D);
}

Zero2CADMainWindow::~Zero2CADMainWindow() {
    if (_stream_timer) _stream_timer->stop();
    stopInferWorker();
    if (_offline_recon_proc && _offline_recon_proc->state() != QProcess::NotRunning) {
        _offline_recon_proc->kill();
        _offline_recon_proc->waitForFinished(400);
    }
    if (_smart_build_proc && _smart_build_proc->state() != QProcess::NotRunning) {
        _smart_build_proc->kill();
        _smart_build_proc->waitForFinished(400);
    }
    if (_train_proc && _train_proc->state() != QProcess::NotRunning) {
        _train_proc->kill();
        _train_proc->waitForFinished(400);
    }
    if (_recorder.isRecording()) _recorder.stop();
    if (_sensor) _sensor->close();
}

void Zero2CADMainWindow::keyPressEvent(QKeyEvent* e) {
    if (qobject_cast<QLineEdit*>(focusWidget()) != nullptr) {
        QMainWindow::keyPressEvent(e);
        return;
    }
    if (e->key() == Qt::Key_1) switchWorkspace(ModeScan3D);
    else if (e->key() == Qt::Key_2) switchWorkspace(ModeCadTrain);
    else if (e->key() == Qt::Key_3) switchWorkspace(ModeRun6DoF);
    else if (e->key() == Qt::Key_4) switchWorkspace(ModePoint2Pose);
    else if (e->key() == Qt::Key_C && _mode == ModeScan3D) onSmartManualSnapClicked();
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

    _btn_demo = new QPushButton("⚡ Demo Mẫu");
    _btn_demo->setToolTip("Bật / Tắt nhanh Demo Mẫu (Model Hokori + File .bag mẫu)");
    _btn_demo->setStyleSheet(
        "QPushButton { background:#d97706; border-color:#f59e0b; color:white; font-weight:800; padding:5px 10px; }"
        "QPushButton:hover { background:#f59e0b; }");
    connect(_btn_demo, &QPushButton::clicked, this, &Zero2CADMainWindow::onQuickDemoClicked);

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
    top_hl->addWidget(_btn_demo);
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

    _btn_stop_source = new QPushButton("⏹");
    _btn_stop_source->setFixedWidth(34);
    _btn_stop_source->setEnabled(false);
    _btn_stop_source->setToolTip("Đóng nguồn phát / Demo hiện tại (Esc)");
    connect(_btn_stop_source, &QPushButton::clicked, this, &Zero2CADMainWindow::closeActiveSource);

    _btn_play_pause = new QPushButton("⏸");
    _btn_play_pause->setFixedWidth(34);
    _btn_play_pause->setEnabled(false);
    _btn_play_pause->setToolTip("Phát / Tạm dừng (Space)");
    connect(_btn_play_pause, &QPushButton::clicked, this, &Zero2CADMainWindow::onPlayPauseClicked);

    _btn_record = new QPushButton("🔴 Quay");
    _btn_record->setEnabled(false);
    _btn_record->setToolTip("Ghi Dataset RGB-D vào output/3d_reconstruction/recordings/");
    connect(_btn_record, &QPushButton::clicked, this, &Zero2CADMainWindow::onRecordToggled);

    _btn_snapshot = new QPushButton("📸");
    _btn_snapshot->setFixedWidth(34);
    _btn_snapshot->setEnabled(false);
    _btn_snapshot->setToolTip("Chụp nhanh cặp color.png + depth.png + intrinsics.json");
    connect(_btn_snapshot, &QPushButton::clicked, this, &Zero2CADMainWindow::onSnapshotClicked);

    top_hl->addWidget(_combo_sources);
    top_hl->addWidget(_btn_stop_source);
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
    connect(_btn_clear_roi, &QPushButton::clicked, this, [this] {
        _video_canvas->clearRoi();
        if (_smart_use_roi_hint) {
            _smart_use_roi_hint = false;
            _smart_scanner.setOptionalFocusRoi(cv::Rect());
            _btn_clear_roi->hide();
            appendLog("↺ Đã bỏ vùng ưu tiên — quay về tách vật tự động giữa khung hình.");
        }
    });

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

    auto* btn_clear_mesh = new QPushButton("🗑 Xóa Lưới");
    btn_clear_mesh->setFixedHeight(26);
    btn_clear_mesh->setToolTip("Xóa sạch lưới hiện tại khỏi khung nhìn 3D");
    btn_clear_mesh->setStyleSheet("QPushButton:hover { border-color:#ef4444; color:#fca5a5; }");
    connect(btn_clear_mesh, &QPushButton::clicked, this, &Zero2CADMainWindow::onClearViewportMeshClicked);

    auto* chk_wire = new QCheckBox("Khung dây");
    auto* chk_white = new QCheckBox("Nền sáng");
    _chk_vp_heatmap = new QCheckBox("Màu độ phủ");
    _chk_vp_heatmap->setChecked(true);
    connect(chk_wire, &QCheckBox::toggled, _viewport_3d, &UnifiedViewport3D::setWireframeMode);
    connect(chk_white, &QCheckBox::toggled, _viewport_3d, &UnifiedViewport3D::setWhiteBackground);
    connect(_chk_vp_heatmap, &QCheckBox::toggled, this, [this](bool checked) {
        _worker_seen_mesh_rev.store(0);
        if (_scene_mgr.hasActiveModelFreeObject()) {
            CanonicalMesh m = _scene_mgr.extractActiveModelFreeLiveMesh(checked);
            if (!m.empty()) _viewport_3d->setCanonicalMesh(m, false, false);
        }
    });

    // Single File I/O Menu Button instead of 4 separate export buttons!
    auto* btn_mesh_io = new QToolButton;
    btn_mesh_io->setText("Tệp 3D ▾");
    btn_mesh_io->setPopupMode(QToolButton::InstantPopup);
    btn_mesh_io->setFixedHeight(26);
    auto* menu_io = new QMenu(btn_mesh_io);
    connect(menu_io->addAction("📂 Mở File 3D (.stl / .ply / .obj)..."), &QAction::triggered, this, &Zero2CADMainWindow::onOpenExternalMeshClicked);
    connect(menu_io->addAction("💾 Lưu Nhị Phân PLY..."), &QAction::triggered, this, [this] {
        if (!_viewport_3d->hasMesh()) return;
        const QString def_p = _current_mesh_path.isEmpty() ? outputSubdir("3d_reconstruction/cad_postprocess") + "/model.ply" : _current_mesh_path;
        const QString p = QFileDialog::getSaveFileName(this, "Lưu PLY", def_p, "PLY (*.ply)");
        if (!p.isEmpty() && _viewport_3d->savePlyFile(p)) {
            _current_mesh_path = p;
            populateOfflineMeshesList();
            appendLog("💾 Đã lưu: " + p);
        }
    });
    connect(menu_io->addAction("📤 Xuất CAD Wavefront OBJ..."), &QAction::triggered, this, [this] {
        if (!_viewport_3d->hasMesh()) return;
        const QString p = QFileDialog::getSaveFileName(this, "Xuất OBJ", outputSubdir("3d_reconstruction/cad_postprocess") + "/model.obj", "OBJ (*.obj)");
        if (!p.isEmpty() && _viewport_3d->saveObjFile(p)) appendLog("📤 Đã xuất OBJ: " + p);
    });
    connect(menu_io->addAction("🖼 Chụp Ảnh Khung 3D (.png)..."), &QAction::triggered, this, [this] {
        const QString p = QFileDialog::getSaveFileName(this, "Lưu Ảnh 3D", outputSubdir("point2pose/screenshots") + "/viewport_3d.png", "PNG (*.png)");
        if (!p.isEmpty() && _viewport_3d->saveScreenshotPng(p)) appendLog("🖼 Đã chụp ảnh 3D: " + p);
    });
    menu_io->addSeparator();
    connect(menu_io->addAction("🗑 Xóa Lưới Khỏi Khung 3D"), &QAction::triggered, this, &Zero2CADMainWindow::onClearViewportMeshClicked);
    btn_mesh_io->setMenu(menu_io);

    vp_bar->addWidget(btn_center);
    vp_bar->addWidget(btn_views);
    vp_bar->addWidget(_btn_vp_eraser);
    vp_bar->addWidget(btn_clean);
    vp_bar->addWidget(btn_undo);
    vp_bar->addWidget(btn_clear_mesh);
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

    // Sub-tab A: Zero-Click Smart Keyframe + Multi-Pass 6-Face Scanner
    auto* tab_live = new QWidget;
    auto* tl_vl = new QVBoxLayout(tab_live);
    tl_vl->setSpacing(6);
    auto* hint_live = new QLabel(
        "Quét 6 Mặt Thông Minh (< 2 GB VRAM):\n"
        "• Chọn Tự động (lọc nghiêm ngặt tay, nhòe & đủ điểm 3D) hoặc Thủ công (bấm [C] / nút Chụp).\n"
        "• Quét đủ hướng Lượt 1 + lật đáy Lượt 2 đến khi Đủ điểm 3D >= 68% rồi Ghép & Đúc!");
    hint_live->setWordWrap(true);
    hint_live->setStyleSheet("color:#cbd5e1; font-size:11px; line-height:1.35;");
    _edit_live_scan_name = new QLineEdit("vat_quet_moi");

    _combo_snap_mode = new QComboBox;
    _combo_snap_mode->addItem("🤖 Tự động chụp khi giữ yên & đủ điểm 3D (Khắt khe)", "auto");
    _combo_snap_mode->addItem("📸 Thủ công — Tự bấm [Chụp Góc] hoặc phím [C]", "manual");

    _bar_live_cov = new QProgressBar;
    _bar_live_cov->setRange(0, 100);
    _bar_live_cov->setValue(0);
    _bar_live_cov->setTextVisible(true);
    _bar_live_cov->setFormat("Đủ điểm 3D: 0% • L1:0 hướng | L2:0 đáy");
    _bar_live_cov->setStyleSheet(
        "QProgressBar { background:#0f172a; border:1px solid #334155; border-radius:4px; text-align:center; color:#f8fafc; font-weight:700; min-height:20px; }"
        "QProgressBar::chunk { background:#f59e0b; border-radius:3px; }");

    _lbl_live_frame_quality = new QLabel("⚪ Khung hình: Chưa thấy vật thể ở vùng trung tâm");
    _lbl_live_frame_quality->setWordWrap(true);
    _lbl_live_frame_quality->setStyleSheet(
        "background:#0f172a; border:1px solid #334155; border-radius:4px; "
        "padding:4px 6px; color:#cbd5e1; font-size:11px; font-weight:600;");

    _lbl_live_scan_hint = new QLabel("⚪ Đặt vật trước camera — khung xanh tự bắt vật ở giữa.");
    _lbl_live_scan_hint->setWordWrap(true);
    _lbl_live_scan_hint->setStyleSheet("color:#fbbf24; font-size:11px; font-weight:600;");

    auto* row_scan_ctrl = new QHBoxLayout;
    _btn_smart_pass1 = new QPushButton("▶ Bắt Đầu Quét (L1)");
    _btn_smart_pass1->setStyleSheet("QPushButton { background:#2563eb; border-color:#60a5fa; color:white; min-height:30px; font-weight:700; }");
    _btn_smart_snap = new QPushButton("📸 Chụp Góc [C]");
    _btn_smart_snap->setStyleSheet("QPushButton { min-height:30px; }");
    _btn_smart_undo = new QPushButton("↩ Bỏ Góc");
    _btn_smart_undo->setToolTip("Xóa góc vừa chụp gần nhất");
    _btn_smart_undo->setStyleSheet("QPushButton { min-height:30px; }");
    row_scan_ctrl->addWidget(_btn_smart_pass1, 1);
    row_scan_ctrl->addWidget(_btn_smart_snap);
    row_scan_ctrl->addWidget(_btn_smart_undo);

    _btn_smart_pass2 = new QPushButton("🔄 Lật Đáy — Quét Lượt 2");
    _btn_smart_pass2->setStyleSheet("QPushButton { background:#7c3aed; border-color:#a78bfa; color:white; min-height:28px; font-weight:600; }");

    _btn_smart_build = new QPushButton("💎 Ghép && Đúc Mesh 3D");
    _btn_smart_build->setStyleSheet("QPushButton { background:#059669; border-color:#10b981; color:white; min-height:32px; font-weight:800; }");
    _bar_smart_build = new QProgressBar;
    _bar_smart_build->setRange(0, 0);
    _bar_smart_build->hide();

    auto* btn_reset_live = new QPushButton("↺ Xóa && Quét Lại");

    _lbl_saved_mesh_path = new QLabel("📁 Nơi lưu mặc định: output/3d_reconstruction/live_scans/<tên>/");
    _lbl_saved_mesh_path->setWordWrap(true);
    _lbl_saved_mesh_path->setStyleSheet(
        "background:#0f172a; border:1px solid #1e293b; border-radius:4px; "
        "padding:4px 6px; color:#94a3b8; font-size:10px;");

    auto* row_saved_actions = new QHBoxLayout;
    _btn_open_mesh_dir = new QPushButton("📂 Mở Thư Mục Lưu");
    _btn_save_mesh_copy = new QPushButton("💾 Lưu Ra Nơi Khác...");
    row_saved_actions->addWidget(_btn_open_mesh_dir);
    row_saved_actions->addWidget(_btn_save_mesh_copy);

    tl_vl->addWidget(hint_live);
    tl_vl->addWidget(new QLabel("Tên vật thể:"));
    tl_vl->addWidget(_edit_live_scan_name);
    tl_vl->addWidget(new QLabel("Chế độ chụp:"));
    tl_vl->addWidget(_combo_snap_mode);
    tl_vl->addWidget(_bar_live_cov);
    tl_vl->addWidget(_lbl_live_frame_quality);
    tl_vl->addWidget(_lbl_live_scan_hint);
    tl_vl->addLayout(row_scan_ctrl);
    tl_vl->addWidget(_btn_smart_pass2);
    tl_vl->addWidget(_btn_smart_build);
    tl_vl->addWidget(_bar_smart_build);
    tl_vl->addWidget(btn_reset_live);
    tl_vl->addWidget(_lbl_saved_mesh_path);
    tl_vl->addLayout(row_saved_actions);

    connect(_edit_live_scan_name, &QLineEdit::returnPressed, this, [this] {
        _edit_live_scan_name->clearFocus();
        setFocus();
    });
    connect(_combo_snap_mode, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &Zero2CADMainWindow::onSmartSnapModeChanged);
    connect(_btn_smart_pass1, &QPushButton::clicked, this, &Zero2CADMainWindow::onSmartStartOrPauseClicked);
    connect(_btn_smart_snap,  &QPushButton::clicked, this, &Zero2CADMainWindow::onSmartManualSnapClicked);
    connect(_btn_smart_undo,  &QPushButton::clicked, this, &Zero2CADMainWindow::onSmartUndoLastSnapClicked);
    connect(_btn_smart_pass2, &QPushButton::clicked, this, &Zero2CADMainWindow::onSmartSwitchPass2Clicked);
    connect(_btn_smart_build, &QPushButton::clicked, this, &Zero2CADMainWindow::onSmartBuildMeshClicked);
    connect(btn_reset_live,   &QPushButton::clicked, this, &Zero2CADMainWindow::onSmartResetClicked);
    connect(_btn_open_mesh_dir, &QPushButton::clicked, this, [this] {
        QString dir = outputSubdir("3d_reconstruction/live_scans");
        if (!_current_mesh_path.isEmpty() && QFileInfo::exists(_current_mesh_path)) {
            dir = QFileInfo(_current_mesh_path).absolutePath();
        } else if (!_smart_scanner.sessionDir().empty()) {
            const QString sdir = QString::fromStdString(_smart_scanner.sessionDir());
            if (QDir(sdir).exists()) dir = QFileInfo(sdir).absolutePath();
        }
        QDesktopServices::openUrl(QUrl::fromLocalFile(dir));
    });
    connect(_btn_save_mesh_copy, &QPushButton::clicked, this, [this] {
        if (!_viewport_3d->hasMesh()) {
            QMessageBox::information(this, "Chưa có Mesh", "Hãy đúc hoặc mở một Mesh 3D trước khi lưu bản sao!");
            return;
        }
        const QString def_name = _edit_live_scan_name->text().trimmed().isEmpty()
            ? "vat_quet_moi" : _edit_live_scan_name->text().trimmed();
        const QString def_path = _current_mesh_path.isEmpty()
            ? outputSubdir("3d_reconstruction/live_scans/" + def_name) + "/" + def_name + "_mesh.ply"
            : _current_mesh_path;
        const QString dst = QFileDialog::getSaveFileName(
            this, "Lưu Mesh 3D (.ply)", def_path, "Stanford PLY (*.ply)");
        if (!dst.isEmpty() && _viewport_3d->savePlyFile(dst)) {
            _current_mesh_path = dst;
            if (_lbl_saved_mesh_path) {
                const QString rel = QDir(resolveProjectRoot()).relativeFilePath(dst);
                _lbl_saved_mesh_path->setText("💾 Đã lưu: " + (rel.startsWith("..") ? dst : rel));
                _lbl_saved_mesh_path->setToolTip(dst);
            }
            populateOfflineMeshesList(dst);
            populateCadFilesList(dst);
            appendLog("💾 Đã lưu bản sao Mesh -> " + dst);
        }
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
    _combo_offline_mode->addItem("⚡ Quét Thông Minh (Auto-Snap 24 Góc — Nhẹ VRAM, Kín 6 Mặt)", "smart_multiview");
    _combo_offline_mode->addItem("Cầm tay xoay quanh vật (GLOMAP SfM)", "sfm");
    _combo_offline_mode->addItem("Bàn xoay 360° (Turntable)", "turntable");
    _combo_offline_mode->addItem("Xoay vật trên tay 360° (In-Hand — Cả Mặt Đáy)", "in_hand");

    _edit_offline_prompt = new QLineEdit("box, cup, bottle, object");
    _edit_offline_prompt->setPlaceholderText("Từ khóa YOLOWorld + SAM2...");
    _chk_offline_promptda = new QCheckBox("Tinh chỉnh chiều sâu PromptDA (±5mm)");
    _chk_offline_promptda->setChecked(true);

    _btn_offline_run = new QPushButton("🚀 Dựng Mesh Độ Chính Xác Cao");
    _btn_offline_run->setStyleSheet("QPushButton { background:#2563eb; border-color:#60a5fa; color:white; min-height:32px; }");
    _bar_offline_prog = new QProgressBar;
    _bar_offline_prog->setRange(0, 100);
    _bar_offline_prog->hide();

    to_vl->addWidget(new QLabel("Bản ghi RGB-D (output/3d_reconstruction/recordings/):"));
    to_vl->addLayout(rec_row);
    to_vl->addWidget(new QLabel("Chế độ quét:"));
    to_vl->addWidget(_combo_offline_mode);
    to_vl->addWidget(new QLabel("Từ khóa tách nền AI (YOLOWorld + SAM2):"));
    to_vl->addWidget(_edit_offline_prompt);
    to_vl->addWidget(_chk_offline_promptda);
    to_vl->addWidget(_btn_offline_run);
    to_vl->addWidget(_bar_offline_prog);

    to_vl->addWidget(new QLabel("Mesh 3D đã xuất (output/3d_reconstruction/):"));
    _list_offline_meshes = new QListWidget;
    _list_offline_meshes->setMaximumHeight(135);
    auto* off_mesh_row = new QHBoxLayout;
    auto* btn_open_scan_mesh = new QPushButton("📂 Mở Mesh (.ply/.obj/.stl)");
    auto* btn_refresh_scan_meshes = new QPushButton("🔄");
    btn_refresh_scan_meshes->setFixedWidth(34);
    btn_refresh_scan_meshes->setToolTip("Làm mới danh sách Mesh 3D đã xuất");
    off_mesh_row->addWidget(btn_open_scan_mesh, 1);
    off_mesh_row->addWidget(btn_refresh_scan_meshes);
    to_vl->addWidget(_list_offline_meshes);
    to_vl->addLayout(off_mesh_row);

    connect(btn_pick_rec, &QPushButton::clicked, this, [this] {
        const QString d = QFileDialog::getExistingDirectory(
            this, "Chọn thư mục Dataset RGB-D", outputSubdir("3d_reconstruction/recordings"));
        if (!d.isEmpty()) {
            _combo_offline_records->addItem("📁 " + QFileInfo(d).fileName(), d);
            _combo_offline_records->setCurrentIndex(_combo_offline_records->count() - 1);
        }
    });
    connect(_combo_offline_records, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this](int) { populateOfflineMeshesList(); });
    connect(_list_offline_meshes, &QListWidget::itemClicked,
            this, &Zero2CADMainWindow::onOfflineMeshListClicked);
    connect(btn_open_scan_mesh, &QPushButton::clicked,
            this, &Zero2CADMainWindow::onOpenScanMeshClicked);
    connect(btn_refresh_scan_meshes, &QPushButton::clicked,
            this, [this] { populateOfflineMeshesList(); });
    connect(_btn_offline_run, &QPushButton::clicked, this, &Zero2CADMainWindow::onRunOfflineReconstructClicked);

    _scan_tabs->addTab(tab_live, "✨ Quét Tự Động 6 Mặt");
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
    _chk_pp_sharpen     = new QCheckBox("Sắc cạnh phẳng"); _chk_pp_sharpen->setChecked(true);
    _chk_pp_align_mm    = new QCheckBox("Chuẩn hóa mm");   _chk_pp_align_mm->setChecked(false);
    _chk_pp_crystallize = new QCheckBox("Khớp Trụ/Phẳng + 8k Δ AI"); _chk_pp_crystallize->setChecked(true);
    pp_grid->addWidget(_chk_pp_bilateral, 0, 0);
    pp_grid->addWidget(_chk_pp_fill_holes, 0, 1);
    pp_grid->addWidget(_chk_pp_cap_base, 1, 0);
    pp_grid->addWidget(_chk_pp_solidify, 1, 1);
    pp_grid->addWidget(_chk_pp_sharpen, 2, 0);
    pp_grid->addWidget(_chk_pp_align_mm, 2, 1);
    pp_grid->addWidget(_chk_pp_crystallize, 3, 0, 1, 2);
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
        const QString dir = outputSubdir("cad2pose/cad_assets/" + name);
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
    auto* grp_cad = new QGroupBox("1. Mô Hình CAD Đầu Vào (CAD_DATA / output)");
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
        {
            std::lock_guard<std::mutex> lk(_infer_mtx);
            _pending_multi_inst = en;
            _pending_temporal = _chk_temporal_smooth->isChecked();
            _has_pending_flags = true;
        }
        _infer_cv.notify_one();
        if (_latest_frame.valid() && (_paused || _source_kind == SourceKind::StaticRgbd || (_source_kind == SourceKind::BagOrDataset && !_bag_auto_play))) {
            submitAsyncInference(_latest_frame, true, true);
        }
    });
    connect(_chk_temporal_smooth, &QCheckBox::toggled, this, [this](bool en) {
        {
            std::lock_guard<std::mutex> lk(_infer_mtx);
            _pending_multi_inst = _chk_multi_inst->isChecked();
            _pending_temporal = en;
            _has_pending_flags = true;
        }
        _infer_cv.notify_one();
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
    connect(btn_snap_infer, &QPushButton::clicked, this, [this] {
        if (_latest_frame.valid()) submitAsyncInference(_latest_frame, true, true);
    });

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
        _scene_mgr.resetTrackingState();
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
        _worker_seen_mesh_rev.store(0);
        _render_snap.has_active_free = false;
        _render_snap.free_entities.clear();
        _render_snap.combined_fg_mask.release();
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
    _combo_sources->addItem("🔌 Chọn Nguồn Hình Ảnh / Mô Phỏng (hoặc Đóng)...", "CLOSE_SOURCE");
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

    for (const QString& base_rec : {outputSubdir("3d_reconstruction/recordings"), root.absoluteFilePath("records")}) {
        QDir rec_root(base_rec);
        if (!rec_root.exists()) continue;
        for (const QString& sub : rec_root.entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Time)) {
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
    QSet<QString> seen_dirs;
    const QStringList search_roots = {
        outputSubdir("3d_reconstruction/recordings"),
        root.absoluteFilePath("records")
    };
    for (const QString& base : search_roots) {
        QDir rdir(base);
        if (!rdir.exists()) continue;
        for (const QString& sub : rdir.entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Time)) {
            const QString full = rdir.absoluteFilePath(sub);
            const QString canon = QFileInfo(full).canonicalFilePath();
            if (seen_dirs.contains(canon)) continue;
            if (QDir(full + "/rgb").exists()) {
                seen_dirs.insert(canon);
                _combo_offline_records->addItem("📁 " + sub, full);
            }
        }
    }
}

void Zero2CADMainWindow::populateOfflineMeshesList(const QString& select_path) {
    if (!_list_offline_meshes) return;
    _list_offline_meshes->clear();
    struct MeshEntry { QString tag; QFileInfo fi; QString rel; };
    QVector<MeshEntry> all_entries;
    QSet<QString> seen_files;
    const QStringList filters = {"*.ply", "*.PLY", "*.obj", "*.OBJ", "*.stl", "*.STL"};

    auto scanOutputGroup = [&](const QString& rel_dir, const QString& tag) {
        const QString base_path = outputSubdir(rel_dir);
        QDir base_dir(base_path);
        if (!base_dir.exists()) return;
        QDirIterator it(base_path, filters, QDir::Files, QDirIterator::Subdirectories);
        while (it.hasNext()) {
            it.next();
            const QFileInfo fi = it.fileInfo();
            const QString rel = base_dir.relativeFilePath(fi.absoluteFilePath());
            if (tag == "Live" && rel.contains("/session_") && fi.fileName() == "mesh.ply") continue;
            const QString canon = fi.canonicalFilePath();
            if (seen_files.contains(canon)) continue;
            seen_files.insert(canon);
            all_entries.push_back({tag, fi, rel});
        }
    };

    scanOutputGroup("3d_reconstruction/live_scans", "Live");
    scanOutputGroup("3d_reconstruction/cad_postprocess", "CAD");
    scanOutputGroup("3d_reconstruction/offline_sfm", "SfM");

    std::sort(all_entries.begin(), all_entries.end(), [](const MeshEntry& a, const MeshEntry& b) {
        return a.fi.lastModified() > b.fi.lastModified();
    });

    const QString target_canon = select_path.isEmpty()
        ? (_current_mesh_path.isEmpty() ? QString() : QFileInfo(_current_mesh_path).canonicalFilePath())
        : QFileInfo(select_path).canonicalFilePath();
    int target_row = -1;
    for (int i = 0; i < all_entries.size(); ++i) {
        const auto& e = all_entries[i];
        const bool is_cad = e.fi.completeBaseName().contains("_cad", Qt::CaseInsensitive);
        const QString icon = is_cad ? "✨ " : "🧱 ";
        const QString stamp = e.fi.lastModified().toString("dd/MM HH:mm");
        auto* item = new QListWidgetItem(
            QString("%1[%2] %3 (%4)").arg(icon, e.tag, e.rel, stamp));
        item->setData(Qt::UserRole, e.fi.absoluteFilePath());
        item->setToolTip(e.fi.absoluteFilePath());
        _list_offline_meshes->addItem(item);
        if (!target_canon.isEmpty() && e.fi.canonicalFilePath() == target_canon) {
            target_row = i;
        }
    }
    if (target_row >= 0) _list_offline_meshes->setCurrentRow(target_row);
}

void Zero2CADMainWindow::populateCadFilesList(const QString& select_path) {
    if (!_list_cad) return;
    _list_cad->clear();
    struct CadEntry { QString tag; QFileInfo fi; };
    QVector<CadEntry> entries;
    QSet<QString> seen;

    auto scanRec = [&](const QString& dir_path, const QString& tag, const QStringList& pat) {
        QDir d(dir_path);
        if (!d.exists()) return;
        QDirIterator it(d.absolutePath(), pat, QDir::Files, QDirIterator::Subdirectories | QDirIterator::FollowSymlinks);
        while (it.hasNext()) {
            const QString p = it.next();
            const QFileInfo fi(p);
            if (tag == "LiveScan" && fi.fileName() == "mesh.ply" && p.contains("/session_")) continue;
            const QString canon = fi.canonicalFilePath();
            if (seen.contains(canon)) continue;
            seen.insert(canon);
            entries.push_back({tag, fi});
        }
    };

    scanRec(outputSubdir("3d_reconstruction/live_scans"), "LiveScan", {"*.ply"});
    scanRec(outputSubdir("3d_reconstruction/cad_postprocess"), "3D-CAD", {"*.ply", "*.stl", "*.obj"});
    scanRec(outputSubdir("3d_reconstruction/offline_sfm"), "SfM", {"*.ply"});
    scanRec(outputSubdir("point2pose/tracked_objects"), "P2P", {"*.ply"});
    scanRec(outputSubdir("cad2pose/cad_assets"), "CAD2Pose", {"*_mesh.ply", "*.stl", "*.obj", "*.ply"});
    scanRec(QDir(resolveProjectRoot()).absoluteFilePath("CAD_DATA"), "ThưViện", {"*_mesh.ply", "*.stl", "*.obj"});

    std::sort(entries.begin(), entries.end(), [](const CadEntry& a, const CadEntry& b) {
        return a.fi.lastModified() > b.fi.lastModified();
    });

    const QString target_canon = select_path.isEmpty()
        ? (_current_mesh_path.isEmpty() ? QString() : QFileInfo(_current_mesh_path).canonicalFilePath())
        : QFileInfo(select_path).canonicalFilePath();
    int target_row = -1;
    for (int i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        const QString stamp = e.fi.lastModified().toString("dd/MM HH:mm");
        auto* item = new QListWidgetItem(
            QString("🧱 [%1] %2 (%3)").arg(e.tag, e.fi.fileName(), stamp));
        item->setData(Qt::UserRole, e.fi.absoluteFilePath());
        item->setToolTip(e.fi.absoluteFilePath());
        _list_cad->addItem(item);
        if (!target_canon.isEmpty() && e.fi.canonicalFilePath() == target_canon) {
            target_row = i;
        }
    }
    if (target_row >= 0) _list_cad->setCurrentRow(target_row);
}

void Zero2CADMainWindow::populateOnnxModelsList(const QString& select_path) {
    _list_onnx->clear();
    const QDir root(resolveProjectRoot());
    QSet<QString> seen_names;
    int target_row = -1;
    const QString target_canon = select_path.isEmpty() ? QString() : QFileInfo(select_path).canonicalFilePath();

    auto scanDir = [&](const QDir& d, const QString& tag) {
        if (!d.exists()) return;
        for (const QFileInfo& fi : d.entryInfoList(QStringList{"*.onnx"}, QDir::Files, QDir::Name)) {
            const QString fn = fi.fileName();
            if (fn.contains("backbone") || fn.contains("npu") || fn.contains("fastsam") || fn.contains("dinov2")) {
                continue;
            }
            const QString base = fi.completeBaseName();
            if (seen_names.contains(base)) continue;
            seen_names.insert(base);
            auto* item = new QListWidgetItem(tag.isEmpty() ? ("📦 " + base) : ("📦 [" + tag + "] " + base));
            item->setData(Qt::UserRole, fi.absoluteFilePath());
            item->setToolTip(fi.absoluteFilePath());
            _list_onnx->addItem(item);
            if (!target_canon.isEmpty() && fi.canonicalFilePath() == target_canon) {
                target_row = _list_onnx->count() - 1;
            }
        }
    };
    scanDir(QDir(outputSubdir("cad2pose/onnx_models")), "Zero2CAD");
    scanDir(QDir(root.absoluteFilePath("models")), "Mẫu");

    if (!select_path.isEmpty() && QFileInfo::exists(select_path) && target_row < 0) {
        const QFileInfo fi(select_path);
        auto* item = new QListWidgetItem("📦 [Ngoài] " + fi.completeBaseName());
        item->setData(Qt::UserRole, fi.absoluteFilePath());
        item->setToolTip(fi.absoluteFilePath());
        _list_onnx->addItem(item);
        target_row = _list_onnx->count() - 1;
    }

    if (target_row >= 0 && target_row < _list_onnx->count()) {
        _list_onnx->setCurrentRow(target_row);
        requestAsyncModelLoad(_list_onnx->item(target_row)->data(Qt::UserRole).toString());
    } else {
        _list_onnx->clearSelection();
    }
}

// ─── Workspace Switching ────────────────────────────────────────────────────

void Zero2CADMainWindow::switchWorkspace(int mode_id) {
    _mode = static_cast<WorkspaceMode>(mode_id);
    if (auto* b = _ws_btn_group->button(mode_id)) b->setChecked(true);
    _right_stack->setCurrentIndex(mode_id);
    _viewport_3d->setEraserMode(false);
    if (_btn_vp_eraser) _btn_vp_eraser->setChecked(false);

    if (_mode == ModeCadTrain) {
        if (_stream_timer && _stream_timer->isActive()) {
            _stream_timer->stop();
            _auto_paused_by_train_tab = true;
        }
    } else if (_auto_paused_by_train_tab) {
        _auto_paused_by_train_tab = false;
        if (_sensor && _sensor->isOpen() && !_paused && (_source_kind != SourceKind::BagOrDataset || _bag_auto_play)) {
            _stream_timer->start(_source_kind == SourceKind::BagOrDataset ? 40 : 25);
        }
    }

    if (_mode == ModeScan3D) {
        // Isolate Scan mode strictly from Workspace ③ CAD .onnx overlays & Workspace ② STL files!
        _latest_poses.erase(
            std::remove_if(_latest_poses.begin(), _latest_poses.end(),
                           [](const ObjectPose& p) { return !p.is_model_free; }),
            _latest_poses.end());
        _viewport_3d->clearPoseInspectionOverlay();
        _video_stage->show();
        _viewport_stage->show();
        _chk_vp_heatmap->show();
        _pill_wire->hide();
        _pill_3d_fov->hide();
        _video_canvas->setInteractionMode(SmartVideoCanvas::InteractionMode::SelectObject);
        if (!_scene_mgr.hasActiveModelFreeObject() && !_scan_has_mesh) {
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
        populateCadFilesList(_current_mesh_path);
        if (!_viewport_3d->hasMesh() && !_current_mesh_path.isEmpty() && QFileInfo::exists(_current_mesh_path)) {
            _viewport_3d->loadMeshFile(_current_mesh_path);
        }
    } else if (_mode == ModeRun6DoF) {
        _viewport_3d->clearMesh();
        _scan_has_mesh = false;
        _video_stage->show();
        _chk_vp_heatmap->hide();
        _pill_wire->show();
        _pill_3d_fov->show();
        _viewport_stage->setVisible(_pill_3d_fov->isChecked());
        _video_canvas->setInteractionMode(SmartVideoCanvas::InteractionMode::RoiCrop2D);
        if (_pill_3d_fov->isChecked()) _center_splitter->setSizes({640, 440});
        if (_latest_frame.valid() && (_paused || _source_kind == SourceKind::StaticRgbd || (_source_kind == SourceKind::BagOrDataset && !_bag_auto_play))) {
            submitAsyncInference(_latest_frame, true, true);
        }
    } else { // ModePoint2Pose
        _viewport_3d->clearPoseInspectionOverlay();
        if (!_scene_mgr.hasActiveModelFreeObject()) {
            _viewport_3d->clearMesh();
            _scan_has_mesh = false;
            _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::LivePointCloud);
            if (_latest_frame.valid()) {
                _viewport_3d->updatePointCloudFromRgbd(_latest_frame, 2);
                _viewport_3d->autoCenter();
            }
        }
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
    if (_demo_active) {
        closeActiveSource();
        return;
    }

    _demo_active = true;
    if (_btn_demo) {
        _btn_demo->setText("⏹ Tắt Demo");
        _btn_demo->setStyleSheet(
            "QPushButton { background:#dc2626; border-color:#ef4444; color:white; font-weight:800; padding:5px 10px; }"
            "QPushButton:hover { background:#b91c1c; }");
    }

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
        requestAsyncModelLoad(_list_onnx->item(best_model)->data(Qt::UserRole).toString());
    }

    int best_bag = -1;
    for (int i = 0; i < _combo_sources->count(); ++i) {
        const QString spec = _combo_sources->itemData(i).toString();
        if (spec.contains("20261118_104237")) { best_bag = i; break; }
        if (best_bag < 0 && spec.startsWith("BAG:")) best_bag = i;
    }
    if (best_bag >= 0) {
        _combo_sources->setCurrentIndex(best_bag);
        if (openSourceSpec(_combo_sources->itemData(best_bag).toString())) {
            // Start auto-stepping in Quick Demo so user immediately sees smooth 6DoF tracking!
            if (!_bag_auto_play) onBagToggleAutoClicked();
        }
    }
}

void Zero2CADMainWindow::closeActiveSource() {
    _session_epoch.fetch_add(1);
    if (_stream_timer) _stream_timer->stop();
    if (_recorder.isRecording()) {
        _recorder.stop();
        updateLiveRecordingIndicator(true);
    }
    if (_sensor) _sensor->close();
    _sensor.reset();
    _mujoco_ptr = nullptr;
    _source_kind = SourceKind::None;

    _paused = false;
    _bag_auto_play = false;
    _bag_at_eof = false;
    _demo_active = false;
    _auto_paused_by_train_tab = false;
    _latest_frame = RgbdFrame();
    _latest_poses.clear();
    _latest_has_gt = false;
    _latest_latency_ms = 0.0;
    _render_snap = SceneRenderSnapshot();
    _need_cloud_autocenter = true;

    requestAsyncTrackerReset();

    if (_btn_demo) {
        _btn_demo->setText("⚡ Demo Mẫu");
        _btn_demo->setStyleSheet(
            "QPushButton { background:#d97706; border-color:#f59e0b; color:white; font-weight:800; padding:5px 10px; }"
            "QPushButton:hover { background:#f59e0b; }");
    }
    if (_combo_sources) {
        QSignalBlocker b(_combo_sources);
        _combo_sources->setCurrentIndex(0);
    }
    if (_btn_stop_source) _btn_stop_source->setEnabled(false);
    if (_btn_play_pause) {
        _btn_play_pause->setEnabled(false);
        _btn_play_pause->setText("⏸");
    }
    if (_btn_record) {
        _btn_record->setEnabled(false);
        _btn_record->setText("🔴 Quay");
    }
    if (_btn_snapshot) _btn_snapshot->setEnabled(false);
    if (_source_ctrl_stack) _source_ctrl_stack->setCurrentIndex(0);
    setActiveSourceBadge("CHƯA MỞ NGUỒN", QColor(71, 85, 105));
    if (_viewport_3d) _viewport_3d->clearPoseInspectionOverlay();

    updateTelemetryReadouts({}, 0.0);
    refreshDisplayViews();
    appendLog("⏹ Đã đóng nguồn phát hiện tại.");
}

void Zero2CADMainWindow::onSourceComboActivated(int index) {
    const QString spec = _combo_sources->itemData(index).toString();
    if (spec.isEmpty() || spec == "CLOSE_SOURCE") {
        closeActiveSource();
        return;
    }

    auto clearDemoBadge = [this] {
        _demo_active = false;
        if (_btn_demo) {
            _btn_demo->setText("⚡ Demo Mẫu");
            _btn_demo->setStyleSheet(
                "QPushButton { background:#d97706; border-color:#f59e0b; color:white; font-weight:800; padding:5px 10px; }"
                "QPushButton:hover { background:#f59e0b; }");
        }
    };

    if (spec == "OPEN_BAG_DIALOG") {
        const QString p = QFileDialog::getOpenFileName(this, "Chọn File RealSense (.bag)", resolveProjectRoot(), "RealSense Bag (*.bag)");
        if (p.isEmpty()) return;
        clearDemoBadge();
        const QString new_spec = "BAG:" + p;
        _combo_sources->addItem("🎞 .bag: " + QFileInfo(p).fileName(), new_spec);
        _combo_sources->setCurrentIndex(_combo_sources->count() - 1);
        openSourceSpec(new_spec);
    } else if (spec == "OPEN_STATIC_DIALOG") {
        clearDemoBadge();
        openStaticRgbdDialog();
    } else if (spec == "MUJOCO_SIM") {
        clearDemoBadge();
        startMuJoCoVirtualSim();
    } else {
        clearDemoBadge();
        openSourceSpec(spec);
    }
}

bool Zero2CADMainWindow::openSourceSpec(const QString& spec) {
    _session_epoch.fetch_add(1);
    _stream_timer->stop();
    if (_sensor) _sensor->close();
    _sensor.reset();
    _mujoco_ptr = nullptr;
    _paused = false;
    _bag_auto_play = false;
    _bag_at_eof = false;
    _auto_paused_by_train_tab = false;
    _latest_has_gt = false;
    _need_cloud_autocenter = true;

    if (spec == "LIVE_REALSENSE") {
        _sensor = std::make_unique<RealSenseLiveSource>(640, 480, 30, false);
        _source_kind = SourceKind::LiveRealSense;
        setActiveSourceBadge("CAMERA REALSENSE LIVE", QColor(16, 185, 129));
        _source_ctrl_stack->setCurrentIndex(0);
    } else if (spec.startsWith("BAG:")) {
        // Non-looping single-step friendly bag source (identical to TMCAD Bag Stepper!)
        _sensor = std::make_unique<RealSenseBagSource>(spec.mid(4).toStdString(), false, false);
        _source_kind = SourceKind::BagOrDataset;
        setActiveSourceBadge("FILE .BAG: " + QFileInfo(spec.mid(4)).fileName(), QColor(56, 189, 248));
        _source_ctrl_stack->setCurrentIndex(1);
    } else if (spec.startsWith("DIR:")) {
        _sensor = std::make_unique<FolderDatasetSource>(spec.mid(4).toStdString(), false);
        _source_kind = SourceKind::BagOrDataset;
        setActiveSourceBadge("BẢN GHI: " + QFileInfo(spec.mid(4)).fileName(), QColor(56, 189, 248));
        _source_ctrl_stack->setCurrentIndex(1);
    } else {
        return false;
    }

    if (!_sensor->open()) {
        QMessageBox::warning(this, "Không mở được nguồn phát",
                             "Không tìm thấy thiết bị RealSense hoặc tệp dữ liệu bị lỗi.");
        _sensor.reset();
        _source_kind = SourceKind::None;
        if (_demo_active) closeActiveSource();
        return false;
    }

    requestAsyncTrackerReset();
    _btn_stop_source->setEnabled(true);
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
        RgbdFrame first_f;
        if (_sensor->grabFrame(first_f) && first_f.valid()) {
            _latest_frame = first_f;
            ++_latest_frame_seq;
            refreshDisplayViews();
        }
        _stream_timer->start(25);
    }

    appendLog("Đã mở nguồn: " + QString::fromStdString(_sensor->deviceName()));
    return true;
}

bool Zero2CADMainWindow::openStaticRgbdDialog() {
    StaticRgbdPickerDialog dlg(resolveProjectRoot() + "/data", this);
    if (dlg.exec() != QDialog::Accepted) return false;
    if (dlg.rgbPath().isEmpty() || dlg.depthPath().isEmpty()) return false;

    _session_epoch.fetch_add(1);
    _stream_timer->stop();
    if (_sensor) _sensor->close();
    _mujoco_ptr = nullptr;
    _latest_has_gt = false;
    _bag_at_eof = false;
    _auto_paused_by_train_tab = false;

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
    setActiveSourceBadge("ẢNH TĨNH RGB-D", QColor(251, 191, 36));
    _btn_stop_source->setEnabled(true);
    _btn_snapshot->setEnabled(true);
    _btn_play_pause->setEnabled(false);

    switchWorkspace(ModeRun6DoF);
    ++_latest_frame_seq;
    refreshDisplayViews();
    submitAsyncInference(_latest_frame, true, true);
    return true;
}

QString Zero2CADMainWindow::findMatchingCadMeshForActiveModel() const {
    const QDir root(resolveProjectRoot());
    QString base = QString::fromStdString(_render_snap.cad_model_name);
    if (base.isEmpty()) {
        base = QString::fromStdString(_scene_mgr.cadModelName());
    }
    if (!base.isEmpty()) {
        const QStringList cands = {
            outputSubdir("cad2pose/cad_assets/" + base) + "/" + base + "_mesh.ply",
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
    _session_epoch.fetch_add(1);
    _stream_timer->stop();
    if (_sensor) _sensor->close();
    _sensor.reset();
    _mujoco_ptr = nullptr;
    _bag_at_eof = false;
    _auto_paused_by_train_tab = false;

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

    requestAsyncTrackerReset();
    _source_ctrl_stack->setCurrentIndex(2);
    setActiveSourceBadge("CAMERA ẢO 3D MUJOCO (60 FPS)", QColor(167, 139, 250));
    _btn_stop_source->setEnabled(true);
    _btn_play_pause->setEnabled(true);
    _btn_play_pause->setText("⏸");
    _btn_record->setEnabled(true);
    _btn_snapshot->setEnabled(true);

    switchWorkspace(ModeRun6DoF);
    _stream_timer->start(25); // Smooth 40 FPS offscreen render with zero GPU context starvation!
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
    // Keep TemporalPoseTracker warm (< 8 ms ICP) during continuous slider drag!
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
        const QString recorded_dir = QString::fromStdString(_recorder.sessionDir());
        const int n = _recorder.stop();
        updateLiveRecordingIndicator(true);
        populateSourcesCombo();
        populateOfflineRecordsCombo();
        if (_combo_offline_records) {
            for (int i = 0; i < _combo_offline_records->count(); ++i) {
                if (_combo_offline_records->itemData(i).toString() == recorded_dir) {
                    _combo_offline_records->setCurrentIndex(i);
                    break;
                }
            }
        }
        appendLog(QString("⏹ Đã lưu %1 frame vào %2").arg(n).arg(recorded_dir));
        if (n > 0 && _mode == ModeScan3D && _scan_tabs) {
            _scan_tabs->setCurrentIndex(1); // Chuyển ngay sang Dựng Offline SfM
            appendLog("➡ Đã nạp bản ghi vừa quay vào mục Dựng Offline SfM — chọn chế độ (In-Hand / GLOMAP / Turntable) rồi bấm '🚀 Dựng Mesh Độ Chính Xác Cao'.");
        }
    } else if (_sensor && _sensor->isOpen()) {
        const QString dir = outputSubdir("3d_reconstruction/recordings") + "/scan_" + QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
        if (_recorder.start(dir.toStdString(), _sensor->intrinsics(), 33, 48)) {
            _last_rec_badge_frames = -1;
            updateLiveRecordingIndicator(true);
            appendLog("🔴 Đang ghi RGB-D vào: " + dir + " (bấm '⏹ Dừng' khi quay đủ các mặt)");
        }
    }
}

void Zero2CADMainWindow::onSnapshotClicked() {
    if (!_latest_frame.valid() || _latest_frame.rgb.empty()) return;
    const QString snap_dir = outputSubdir("3d_reconstruction/snapshots") + "/snapshot_" + QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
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
    _bag_at_eof = false;
    _btn_bag_auto->setText("▶ Tự Động");
    _btn_play_pause->setText("▶");
    if (_sensor->restart()) {
        _bag_frame_idx = 0;
        _bag_lat_sum = 0.0; _bag_lat_min = 9999.0; _bag_lat_max = 0.0; _bag_lat_cnt = 0;
        requestAsyncTrackerReset();
        onBagStepNextClicked();
    }
}

void Zero2CADMainWindow::onBagToggleAutoClicked() {
    if (!_sensor || _source_kind != SourceKind::BagOrDataset) return;
    if (_bag_at_eof) {
        _bag_at_eof = false;
        if (_sensor->restart()) {
            _bag_frame_idx = 0;
            _bag_lat_sum = 0.0; _bag_lat_min = 9999.0; _bag_lat_max = 0.0; _bag_lat_cnt = 0;
            requestAsyncTrackerReset();
            onBagStepNextClicked();
        }
        _bag_auto_play = true;
        _paused = false;
        _btn_bag_auto->setText("⏸ Tạm Dừng");
        _btn_play_pause->setText("⏸");
        _stream_timer->start(40);
        return;
    }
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
    if (_bag_at_eof) {
        _bag_at_eof = false;
        if (_sensor->restart()) {
            _bag_frame_idx = 0;
            _bag_lat_sum = 0.0; _bag_lat_min = 9999.0; _bag_lat_max = 0.0; _bag_lat_cnt = 0;
            requestAsyncTrackerReset();
        }
    }
    RgbdFrame f;
    if (!_sensor->grabFrame(f) || !f.valid()) {
        _bag_at_eof = true;
        _bag_auto_play = false;
        _paused = true;
        _stream_timer->stop();
        _btn_bag_auto->setText("▶ Chạy Lại");
        _btn_play_pause->setText("▶");
        appendLog(QString("🎉 Đã duyệt hết %1 frame (Trung bình: %2 ms/frame).")
                      .arg(_bag_frame_idx)
                      .arg(_bag_lat_cnt > 0 ? (_bag_lat_sum / _bag_lat_cnt) : 0.0, 0, 'f', 1));
        return;
    }

    _latest_frame = f;
    ++_latest_frame_seq;
    ++_tick_count;
    ++_bag_frame_idx;
    if (_recorder.isRecording()) {
        _recorder.enqueue(f);
        updateLiveRecordingIndicator();
    }

    const int tot = std::max(_bag_frame_idx, _sensor->estimatedTotalFrames());
    _slider_bag->setMaximum(tot);
    _slider_bag->setValue(_bag_frame_idx);
    _lbl_bag_progress->setText(QString("Frame: %1 / %2").arg(_bag_frame_idx).arg(tot));

    // Paint video frame immediately, then dispatch AI inference asynchronously to worker thread!
    refreshDisplayViews();
    {
        std::lock_guard<std::mutex> lk(_infer_mtx);
        _infer_job_is_bag_step = true;
    }
    submitAsyncInference(_latest_frame, false, true);
}

// ─── Async Latest-Frame Inference Worker (Zero UI Blocking!) ────────────────

void Zero2CADMainWindow::startInferWorker() {
    if (_infer_thread.joinable()) return;
    _infer_stop = false;
    _infer_has_job = false;
    _infer_thread = std::thread([this] {
        while (true) {
            bool do_reset = false;
            bool do_flags = false;
            bool flags_multi = false, flags_temp = true;
            bool do_load_onnx = false;
            QString load_path;
            bool has_frame_job = false;
            RgbdFrame job_f;
            cv::Rect job_roi;
            bool run_cad = true;
            bool single_shot = false;
            bool want_fg_mask = false;
            bool want_live_mesh = false;
            bool cov_color = true;
            bool use_smart_scan = false;
            bool is_bag_step = false;
            uint64_t job_epoch = 0;
            uint64_t job_seq = 0;
            {
                std::unique_lock<std::mutex> lk(_infer_mtx);
                _infer_cv.wait(lk, [this] {
                    return _infer_stop || _pending_reset_track || _has_pending_flags || _has_pending_onnx || _infer_has_job;
                });
                if (_infer_stop) break;
                if (_pending_reset_track) {
                    do_reset = true;
                    _pending_reset_track = false;
                }
                if (_has_pending_flags) {
                    do_flags = true;
                    flags_multi = _pending_multi_inst;
                    flags_temp = _pending_temporal;
                    _has_pending_flags = false;
                }
                if (_has_pending_onnx) {
                    do_load_onnx = true;
                    load_path = _pending_onnx_path;
                    flags_multi = _pending_multi_inst;
                    flags_temp = _pending_temporal;
                    _has_pending_onnx = false;
                }
                if (_infer_has_job) {
                    has_frame_job = true;
                    job_f = _infer_job_frame;
                    job_roi = _infer_job_roi;
                    run_cad = _infer_job_run_cad;
                    single_shot = _infer_job_single_shot;
                    want_fg_mask = _infer_job_want_fg_mask;
                    want_live_mesh = _infer_job_want_live_mesh;
                    cov_color = _infer_job_cov_color;
                    use_smart_scan = _infer_job_use_smart_scan;
                    is_bag_step = _infer_job_is_bag_step;
                    job_epoch = _infer_job_epoch;
                    job_seq = _infer_job_seq;
                    _infer_active_seq = job_seq;
                    _infer_job_is_bag_step = false;
                    _infer_has_job = false;
                    _infer_busy.store(true, std::memory_order_release);
                }
            }

            if (do_reset) {
                _scene_mgr.resetTrackingState();
                _smart_scanner.reset();
                _worker_seen_mesh_rev.store(0);
            }
            if (do_flags) {
                _scene_mgr.setMultiInstanceEnabled(flags_multi);
                _scene_mgr.setTemporalTrackingEnabled(flags_temp);
            }
            if (do_load_onnx) {
                const bool ok = _scene_mgr.loadCadModelOnnx(load_path.toStdString(), flags_multi, flags_temp);
                uint64_t dummy_rev = _worker_seen_mesh_rev.load();
                SceneRenderSnapshot snap = ok
                    ? _scene_mgr.captureRenderSnapshot(false, false, true, dummy_rev, _worker_seen_cov_mode)
                    : SceneRenderSnapshot{};
                QMetaObject::invokeMethod(this, [this, ok, load_path, snap = std::move(snap)]() mutable {
                    if (!ok) {
                        appendLog("❌ Không nạp được model ONNX: " + QFileInfo(load_path).fileName());
                        return;
                    }
                    _render_snap = std::move(snap);
                    appendLog(QString("📦 Đã nạp nóng Model: %1 (Đường chéo %2 mm)")
                                  .arg(QString::fromStdString(_render_snap.cad_model_name))
                                  .arg(_render_snap.cad_bounding_diag_m * 1000.0, 0, 'f', 1));
                    if (_source_kind == SourceKind::MuJoCoSim && _mujoco_ptr) {
                        const QString cad_mesh = findMatchingCadMeshForActiveModel();
                        if (!cad_mesh.isEmpty() && QFileInfo::exists(cad_mesh)) {
                            _mujoco_ptr->loadTargetMesh(cad_mesh.toStdString());
                        }
                    } else if (_latest_frame.valid() && (_paused || _source_kind == SourceKind::StaticRgbd || (_source_kind == SourceKind::BagOrDataset && !_bag_auto_play))) {
                        submitAsyncInference(_latest_frame, true, true);
                    }
                }, Qt::QueuedConnection);
            }

            if (!has_frame_job) continue;
            if (job_epoch != _session_epoch.load()) {
                finishInferJobSeq(job_seq);
                continue;
            }

            const auto t0 = std::chrono::steady_clock::now();
            std::vector<ObjectPose> poses;
            SceneRenderSnapshot snap;
            SmartFrameStatus smart_st;
            bool used_smart = false;

            if (use_smart_scan) {
                used_smart = true;
                smart_st = _smart_scanner.processFrame(job_f);
                snap.combined_fg_mask = smart_st.fg_mask;
                if (smart_st.object_detected) {
                    ObjectPose p;
                    p.valid = true;
                    p.is_model_free = true;
                    p.instance_id = 1;
                    p.model_name = smart_st.has_table_plane ? "AUTO-TABLE" : "AUTO-HAND";
                    p.R = smart_st.obb_R_cam;
                    p.t = smart_st.centroid_cam;
                    fillEulerDeg(p);
                    p.confidence = smart_st.has_table_plane ? 0.96f : 0.90f;
                    p.method = smart_st.has_table_plane ? "ZERO_CLICK_TABLE" : "ZERO_CLICK_HAND";
                    poses.push_back(p);

                    FreeEntitySnapshot fe;
                    fe.instance_id = 1;
                    fe.bbox_min = -smart_st.obb_half_extents;
                    fe.bbox_max =  smart_st.obb_half_extents;
                    fe.state = ModelFreeState::TRACKING;
                    fe.fused_keyframes = smart_st.total_count;
                    fe.coverage_ratio = std::min(1.0f, static_cast<float>(smart_st.total_count) / 24.0f);
                    snap.free_entities.push_back(fe);
                    snap.has_active_free = true;
                    snap.active_free = fe;
                }
            } else {
                poses = _scene_mgr.processFrame(job_f, run_cad, job_roi, single_shot, /*include_hold_poses=*/true);
                uint64_t seen_rev = _worker_seen_mesh_rev.load();
                snap = _scene_mgr.captureRenderSnapshot(
                    want_fg_mask, want_live_mesh, cov_color, seen_rev, _worker_seen_cov_mode);
                _worker_seen_mesh_rev.store(seen_rev);
            }
            const double lat_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            QMetaObject::invokeMethod(this, [this, poses = std::move(poses), snap = std::move(snap), smart_st, used_smart, lat_ms, is_bag_step, job_epoch, job_seq]() mutable {
                if (job_epoch != _session_epoch.load()) {
                    finishInferJobSeq(job_seq);
                    return;
                }
                _latest_poses = std::move(poses);
                _render_snap = std::move(snap);
                _latest_latency_ms = lat_ms;
                if (used_smart) {
                    _latest_smart_status = smart_st;
                    if (smart_st.just_snapped || smart_st.manual_rejected) {
                        appendLog(QString::fromStdString(smart_st.gate_reason));
                    }
                }

                if (is_bag_step && _source_kind == SourceKind::BagOrDataset) {
                    _bag_lat_sum += lat_ms;
                    _bag_lat_cnt++;
                    _bag_lat_min = std::min(_bag_lat_min, lat_ms);
                    _bag_lat_max = std::max(_bag_lat_max, lat_ms);
                    _lbl_bag_latency->setText(QString("Độ trễ: Min %1 | Avg %2 | Max %3 ms")
                                                  .arg(_bag_lat_min, 0, 'f', 1)
                                                  .arg(_bag_lat_sum / _bag_lat_cnt, 0, 'f', 1)
                                                  .arg(_bag_lat_max, 0, 'f', 1));
                }

                if ((_mode == ModeScan3D || _mode == ModePoint2Pose) && _render_snap.has_new_live_mesh) {
                    _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
                    _viewport_3d->setCanonicalMesh(
                        _render_snap.live_mesh, false, _render_snap.active_free.fused_keyframes <= 2);
                } else if (_mode == ModeRun6DoF && _pill_3d_fov->isChecked() && _latest_frame.valid()) {
                    _viewport_3d->setPoseInspectionOverlay(
                        _latest_poses, _latest_frame.intrinsics, _render_snap.cad_surface_pts);
                }

                updateTelemetryReadouts(_latest_poses, lat_ms);
                refreshDisplayViews();
                finishInferJobSeq(job_seq);
            }, Qt::QueuedConnection);
        }
    });
}

void Zero2CADMainWindow::finishInferJobSeq(uint64_t completed_seq) {
    std::lock_guard<std::mutex> lk(_infer_mtx);
    if (_infer_active_seq == completed_seq) {
        _infer_active_seq = 0;
    }
    _infer_busy.store(_infer_has_job || (_infer_active_seq != 0), std::memory_order_release);
}

void Zero2CADMainWindow::stopInferWorker() {
    {
        std::lock_guard<std::mutex> lk(_infer_mtx);
        _infer_stop = true;
        _infer_has_job = false;
        _has_pending_onnx = false;
        _has_pending_flags = false;
        _pending_reset_track = false;
    }
    _infer_cv.notify_all();
    if (_infer_thread.joinable()) _infer_thread.join();
    {
        std::lock_guard<std::mutex> lk(_infer_mtx);
        _infer_has_job = false;
        _infer_active_seq = 0;
        _infer_busy.store(false, std::memory_order_release);
    }
}

void Zero2CADMainWindow::requestAsyncTrackerReset() {
    _latest_smart_status = SmartFrameStatus();
    _smart_use_roi_hint = false;
    if (_btn_clear_roi && (_mode != ModeRun6DoF || !_video_canvas->hasActiveRoi())) {
        _btn_clear_roi->hide();
    }
    if (_btn_smart_pass1) {
        _btn_smart_pass1->setText("▶ Bắt Đầu Quét (L1)");
        _btn_smart_pass1->setStyleSheet("QPushButton { background:#2563eb; border-color:#60a5fa; color:white; min-height:30px; font-weight:700; }");
    }
    {
        std::lock_guard<std::mutex> lk(_infer_mtx);
        _pending_reset_track = true;
        _infer_has_job = false;
        _infer_busy.store(_infer_active_seq != 0, std::memory_order_release);
    }
    _infer_cv.notify_one();
}

void Zero2CADMainWindow::submitAsyncInference(const RgbdFrame& frame, bool single_shot, bool force_override) {
    if (!frame.valid()) return;
    if (!force_override && _infer_busy.load(std::memory_order_acquire)) return; // Latest-frame drop during live stream: zero stale backlog!

    const bool run_cad = (_mode == ModeRun6DoF) || (_mode == ModePoint2Pose && _chk_p2p_hybrid->isChecked());
    const cv::Rect roi = (_mode == ModeRun6DoF)
                             ? _video_canvas->currentRoiImageSpace(frame.rgb.cols, frame.rgb.rows)
                             : cv::Rect();
    const bool want_fg = (_mode == ModeScan3D || _mode == ModePoint2Pose);
    const bool want_mesh = (_mode == ModePoint2Pose) && _viewport_stage->isVisible();
    const bool cov_col = _chk_vp_heatmap ? _chk_vp_heatmap->isChecked() : true;
    const bool use_smart_scan = (_mode == ModeScan3D) && (!_scan_tabs || _scan_tabs->currentIndex() == 0);
    const uint64_t epoch = _session_epoch.load();
    {
        std::lock_guard<std::mutex> lk(_infer_mtx);
        _infer_job_frame = frame;
        _infer_job_frame.rgb = frame.rgb.clone();
        _infer_job_frame.depth_z16 = frame.depth_z16.clone();
        _infer_job_roi = roi;
        _infer_job_run_cad = run_cad;
        _infer_job_single_shot = single_shot;
        _infer_job_want_fg_mask = want_fg;
        _infer_job_want_live_mesh = want_mesh;
        _infer_job_cov_color = cov_col;
        _infer_job_use_smart_scan = use_smart_scan;
        _infer_job_epoch = epoch;
        _infer_job_seq = ++_infer_latest_seq;
        _infer_has_job = true;
        _infer_busy.store(true, std::memory_order_release);
    }
    _infer_cv.notify_one();
}

void Zero2CADMainWindow::onStreamTick() {
    if (_paused || !_sensor || !_sensor->isOpen()) return;

    if (_source_kind == SourceKind::BagOrDataset) {
        // Advance .bag / Dataset frame ONLY when async worker finished previous frame -> 0 UI lag & 0 skipped frames!
        if (_bag_auto_play && !_infer_busy.load()) {
            onBagStepNextClicked();
        }
        return;
    }

    RgbdFrame frame;
    if (!_sensor->grabFrame(frame) || !frame.valid()) return;
    _latest_frame = frame;
    ++_latest_frame_seq;
    ++_tick_count;

    if (_sensor->hasGroundTruthPose()) {
        _latest_has_gt = true;
        _sensor->getGroundTruthPose(_latest_gt_R, _latest_gt_t);
    } else {
        _latest_has_gt = false;
    }

    if (_recorder.isRecording()) {
        _recorder.enqueue(frame);
        updateLiveRecordingIndicator();
    }

    if (_mode != ModeCadTrain) {
        submitAsyncInference(frame, false, false);
    }
    refreshDisplayViews();
}

// ─── Rendering & Telemetry Readouts ─────────────────────────────────────────

void Zero2CADMainWindow::refreshDisplayViews() {
    if (!_latest_frame.valid() || _latest_frame.rgb.empty()) return;

    if (_video_stage->isVisible()) {
        _video_canvas->updateSceneView(
            _latest_frame, _latest_frame_seq, _latest_poses, _render_snap, _paused,
            _latest_has_gt, _latest_gt_R, _latest_gt_t, _latest_latency_ms);

        if (_depth_label->isVisible() && _last_depth_vis_seq != _latest_frame_seq) {
            _last_depth_vis_seq = _latest_frame_seq;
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

    // Update live scan progress readouts (Smart Auto-Snap in Workspace ① or Point2Pose in Workspace ④)
    if (_mode == ModeScan3D && (!_scan_tabs || _scan_tabs->currentIndex() == 0)) {
        const auto& st = _latest_smart_status;
        if (_bar_live_cov) {
            _bar_live_cov->setRange(0, 100);
            _bar_live_cov->setValue(std::clamp(st.readiness_pct, 0, 100));
            _bar_live_cov->setFormat(
                QString("Đủ điểm 3D: %1% • L1:%2 hướng | L2:%3 đáy (%4k pts)")
                    .arg(st.readiness_pct)
                    .arg(st.distinct_views_p1)
                    .arg(st.distinct_views_p2)
                    .arg(st.total_valid_3d_pts / 1000.0, 0, 'f', 0));
            const QString chunk_col = (st.readiness_pct >= 70) ? "#10b981"
                                    : (st.readiness_pct >= 50 ? "#0ea5e9" : "#f59e0b");
            _bar_live_cov->setStyleSheet(
                QString("QProgressBar { background:#0f172a; border:1px solid #334155; border-radius:4px; text-align:center; color:#f8fafc; font-weight:700; min-height:20px; }"
                        "QProgressBar::chunk { background:%1; border-radius:3px; }").arg(chunk_col));
        }
        if (_lbl_live_frame_quality) {
            const QString qtxt = st.frame_quality_text.empty()
                ? "⚪ Khung hình: Chưa thấy vật thể ở vùng trung tâm"
                : QString::fromStdString(st.frame_quality_text);
            _lbl_live_frame_quality->setText(qtxt);
            if (st.frame_quality_ok) {
                _lbl_live_frame_quality->setStyleSheet(
                    "background:#052e16; border:1px solid #16a34a; border-radius:4px; "
                    "padding:4px 6px; color:#86efac; font-size:11px; font-weight:700;");
            } else {
                _lbl_live_frame_quality->setStyleSheet(
                    "background:#0f172a; border:1px solid #334155; border-radius:4px; "
                    "padding:4px 6px; color:#fbbf24; font-size:11px; font-weight:600;");
            }
        }
        if (_lbl_live_scan_hint && (!_smart_build_proc || _smart_build_proc->state() == QProcess::NotRunning) && !_scan_has_mesh) {
            if (!st.gate_reason.empty()) {
                _lbl_live_scan_hint->setText(QString::fromStdString(st.gate_reason));
            } else if (!st.object_detected) {
                _lbl_live_scan_hint->setText("⚪ Đặt vật vào vùng giữa khung hình (0.22m – 0.85m) để tự tách vật.");
            } else if (!st.capturing) {
                const QString env_tag = !st.has_table_plane ? "Cầm tay" : (st.lifted_in_hand ? "Giơ trên tay" : "Trên bàn");
                _lbl_live_scan_hint->setText(QString("🟢 Đã bắt vật (%1) — bấm [▶ Bắt Đầu Quét (L1)]!").arg(env_tag));
            } else {
                _lbl_live_scan_hint->setText(QString("🔄 Lượt %1 • Xoay thêm sang góc mới để tự chụp!").arg(st.active_pass));
            }

            if (st.just_snapped) {
                _lbl_live_scan_hint->setStyleSheet("color:#4ade80; font-size:11px; font-weight:700;");
            } else if (!st.object_detected || (st.has_table_plane && st.hand_detected && !st.lifted_in_hand) || !st.is_steady) {
                _lbl_live_scan_hint->setStyleSheet("color:#fbbf24; font-size:11px; font-weight:600;");
            } else if (!st.capturing) {
                _lbl_live_scan_hint->setStyleSheet("color:#34d399; font-size:11px; font-weight:600;");
            } else {
                _lbl_live_scan_hint->setStyleSheet("color:#38bdf8; font-size:11px; font-weight:600;");
            }
        }
        if (_viewport_stage->isVisible() && !_scan_has_mesh && !_viewport_3d->hasMesh() && (_need_cloud_autocenter || (_tick_count % 2 == 0))) {
            _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::LivePointCloud);
            _viewport_3d->updatePointCloudFromRgbd(_latest_frame, 3);
            if (_need_cloud_autocenter) {
                _viewport_3d->autoCenter();
                _need_cloud_autocenter = false;
            }
        }
    } else if ((_mode == ModeScan3D || _mode == ModePoint2Pose) && _viewport_stage->isVisible()) {
        if (_render_snap.has_active_free) {
            const auto& af = _render_snap.active_free;
            const int cov = static_cast<int>(std::round(af.coverage_ratio * 100.0f));
            _bar_live_cov->setRange(0, 100);
            _bar_live_cov->setValue(cov);
            _bar_live_cov->setFormat("Độ phủ các mặt: %p%");
            if (af.state == ModelFreeState::OCCLUDED_MEMORY) {
                _lbl_live_scan_hint->setText("🟡 Vật đang bị che khuất — đưa vật lại vào khung hình để tự bắt tiếp!");
            } else if (cov >= 75) {
                _lbl_live_scan_hint->setText("🟢 Đã phủ đủ góc nhìn! Có thể bấm [💎 Kết Tinh Thành Mesh CAD].");
            } else {
                _lbl_live_scan_hint->setText(QString("🟢 Đang bám & đắp lưới (%1 góc chuẩn)...").arg(af.fused_keyframes));
            }
        } else if (!_viewport_3d->hasMesh() && (_need_cloud_autocenter || (_tick_count % 2 == 0))) {
            _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::LivePointCloud);
            _viewport_3d->updatePointCloudFromRgbd(_latest_frame, 3);
            if (_need_cloud_autocenter) {
                _viewport_3d->autoCenter();
                _need_cloud_autocenter = false;
            }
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
            QString st;
            if (p.is_hold) st += QString(" [HOLD +%1f]").arg(p.hold_age_frames);
            if (p.method.find("OCCLUDED") != std::string::npos) st += " [CHE KHUẤT]";
            _list_p2p_entities->addItem(
                QString("%1 %2%3 • Z=%4m | Yaw=%5°")
                    .arg(kind)
                    .arg(QString::fromStdString(p.model_name))
                    .arg(st)
                    .arg(p.t[2], 0, 'f', 2)
                    .arg(p.yaw_deg, 0, 'f', 1));
        }
    }

    const int d_pts = _render_snap.last_valid_depth_pts;
    if (poses.empty() || !poses.front().valid) {
        if (_mode == ModeRun6DoF && _render_snap.cad_model_name.empty()) {
            _lbl_pose_summary->setStyleSheet("background:#1e293b; color:#cbd5e1; border-radius:5px; padding:6px 8px; font-weight:bold;");
            _lbl_pose_summary->setText("⚪ Chưa nạp Model .onnx — hãy click chọn 1 model ở mục 1 phía trên");
        } else {
            _lbl_pose_summary->setStyleSheet("background:#3f1d2e; color:#fbcfe8; border-radius:5px; padding:6px 8px; font-weight:bold;");
            _lbl_pose_summary->setText(QString("🔍 Đang quét tìm vật thể (%1 điểm Depth)").arg(d_pts));
        }
        return;
    }

    const auto& p = poses.front();
    if (p.is_hold) {
        _lbl_pose_summary->setStyleSheet("background:#451a03; color:#fde68a; border-radius:5px; padding:6px 8px; font-weight:bold;");
        _lbl_pose_summary->setText(QString("🟡 Giữ tạm [HOLD +%1f]  •  %2 vật  •  %3 ms")
                                       .arg(p.hold_age_frames)
                                       .arg(poses.size())
                                       .arg(latency_ms, 0, 'f', 1));
    } else {
        _lbl_pose_summary->setStyleSheet("background:#064e3b; color:#a7f3d0; border-radius:5px; padding:6px 8px; font-weight:bold;");
        _lbl_pose_summary->setText(QString("🟢 Khóa %1 vật  •  Fit %2%  •  %3 ms")
                                       .arg(poses.size())
                                       .arg(p.confidence * 100.0f, 0, 'f', 0)
                                       .arg(latency_ms, 0, 'f', 1));
    }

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
    if (_mode == ModeScan3D) {
        const int r = 90;
        const int x0 = std::max(0, u - r);
        const int y0 = std::max(0, v - r);
        const int rw = std::min(_latest_frame.rgb.cols - x0, 2 * r);
        const int rh = std::min(_latest_frame.rgb.rows - y0, 2 * r);
        _smart_scanner.setOptionalFocusRoi(cv::Rect(x0, y0, rw, rh));
        _smart_use_roi_hint = true;
        if (_btn_clear_roi) _btn_clear_roi->show();
        submitAsyncInference(_latest_frame, false, true);
        appendLog(QString("🎯 Đã ưu tiên vùng quanh (%1, %2) — bấm [✕ Xóa ROI] để tự động toàn khung.").arg(u).arg(v));
        return;
    }

    const QString raw_name = _edit_p2p_name->text();
    const std::string label = raw_name.trimmed().isEmpty() ? "vat_la" : raw_name.trimmed().toStdString();

    const int id = _scene_mgr.spawnModelFreeFromClick(_latest_frame, cv::Point(u, v), label);
    if (id > 0) {
        CanonicalMesh m = _scene_mgr.extractActiveModelFreeLiveMesh(_chk_vp_heatmap->isChecked());
        if (!m.empty()) {
            _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
            _viewport_3d->setCanonicalMesh(m, true, true);
        }
        submitAsyncInference(_latest_frame, false, true);
        appendLog(QString("🎯 Đã bắt dính vật thể '%1' (#%2) tại (%3, %4).").arg(QString::fromStdString(label)).arg(id).arg(u).arg(v));
    }
}

void Zero2CADMainWindow::onCanvasBoxSelected(const QRect& img_rect) {
    if (!_latest_frame.valid()) return;
    if (_mode == ModeScan3D) {
        const cv::Rect box(img_rect.x(), img_rect.y(), img_rect.width(), img_rect.height());
        _smart_scanner.setOptionalFocusRoi(box);
        _smart_use_roi_hint = true;
        if (_btn_clear_roi) _btn_clear_roi->show();
        submitAsyncInference(_latest_frame, false, true);
        appendLog("🎯 Đã ưu tiên vùng vừa khoanh — bấm [✕ Xóa ROI] để tự động toàn khung.");
        return;
    }

    const QString raw_name = _edit_p2p_name->text();
    const std::string label = raw_name.trimmed().isEmpty() ? "vat_la" : raw_name.trimmed().toStdString();

    const cv::Rect box(img_rect.x(), img_rect.y(), img_rect.width(), img_rect.height());
    const int id = _scene_mgr.spawnModelFreeFromBox(_latest_frame, box, label);
    if (id > 0) {
        CanonicalMesh m = _scene_mgr.extractActiveModelFreeLiveMesh(_chk_vp_heatmap->isChecked());
        if (!m.empty()) {
            _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
            _viewport_3d->setCanonicalMesh(m, true, true);
        }
        submitAsyncInference(_latest_frame, false, true);
        appendLog(QString("🎯 Đã khoanh vùng vật thể '%1' (#%2).").arg(QString::fromStdString(label)).arg(id));
    }
}

void Zero2CADMainWindow::onCanvasRoiChanged(bool active) {
    _btn_clear_roi->setVisible(active);
    _scene_mgr.resetTrackingState();
    if (_latest_frame.valid() && (_paused || _source_kind == SourceKind::StaticRgbd || (_source_kind == SourceKind::BagOrDataset && !_bag_auto_play))) {
        submitAsyncInference(_latest_frame, true, true);
    }
}

// ─── Workspace ① Actions: Smart Keyframe Scan, Offline SfM & CAD Crystallization ──

void Zero2CADMainWindow::runAsynccrystallizeOnMesh(const QString& input_ply, bool switch_to_train_after) {
    const QString script = resolveProjectRoot() + "/python/cad_postprocess/crystallize_cad.py";
    if (!QFileInfo::exists(script)) {
        if (switch_to_train_after) switchWorkspace(ModeCadTrain);
        return;
    }
    const QFileInfo fi_in(input_ply);
    if (fi_in.exists()) {
        const QString backup_ply = fi_in.absolutePath() + "/" + fi_in.completeBaseName() + ".raw_backup.ply";
        if (!QFileInfo::exists(backup_ply)) {
            QFile::copy(input_ply, backup_ply);
        }
    }
    auto* proc = new QProcess(this);
    proc->setProcessChannelMode(QProcess::MergedChannels);
    connect(proc, &QProcess::errorOccurred, this,
            [this, proc, switch_to_train_after](QProcess::ProcessError err) {
                appendLog("⚠ Lỗi tiến trình kết tinh CAD (" + QString::number(static_cast<int>(err)) + "): " + proc->errorString());
                if (err == QProcess::FailedToStart) {
                    if (switch_to_train_after) switchWorkspace(ModeCadTrain);
                    proc->deleteLater();
                }
            });
    connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this, proc, input_ply, switch_to_train_after](int code, QProcess::ExitStatus) {
                if (code == 0 && QFileInfo::exists(input_ply)) {
                    _viewport_3d->loadMeshFile(input_ply);
                    appendLog("💎 Đã kết tinh chuẩn CAD (Mặt Phẳng/Trụ + 8k Δ Hierarchy): " + input_ply);
                }
                if (switch_to_train_after) switchWorkspace(ModeCadTrain);
                proc->deleteLater();
            });
    proc->start(resolvePythonBin(), {script, input_ply, "-o", input_ply, "--target-tris", "8000"});
}

void Zero2CADMainWindow::onSmartStartOrPauseClicked() {
    if (_edit_live_scan_name) _edit_live_scan_name->clearFocus();
    setFocus();
    if (!_sensor || !_sensor->isOpen() || !_latest_frame.valid()) {
        QMessageBox::information(this, "Chưa có Camera", "Hãy mở Camera RealSense (hoặc file .bag / Dataset) ở thanh nguồn trên cùng trước!");
        return;
    }
    if (_smart_scanner.isCapturing()) {
        _smart_scanner.pauseCapture();
        if (_btn_smart_pass1) {
            _btn_smart_pass1->setText(QString("▶ Tiếp Tục Quét (L%1)").arg(_smart_scanner.activePass()));
            _btn_smart_pass1->setStyleSheet("QPushButton { background:#2563eb; border-color:#60a5fa; color:white; min-height:30px; font-weight:700; }");
        }
        appendLog(QString("⏸ Đã tạm dừng Smart Scanner (%1 góc đã lưu).").arg(_smart_scanner.totalSnapped()));
        return;
    }

    const QString clean_name = sanitizeScanName(_edit_live_scan_name->text());
    if (_scan_has_mesh) {
        _smart_scanner.reset();
        _scan_has_mesh = false;
        _btn_smart_pass1->setText("▶ Bắt Đầu Quét (L1)");
        appendLog(QString("🆕 Mở phiên quét mới cho '%1' (không gộp đè phiên cũ).").arg(clean_name));
    }

    QString session_dir = QString::fromStdString(_smart_scanner.sessionDir());
    if (session_dir.isEmpty()) {
        const QString ts = QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
        session_dir = outputSubdir("3d_reconstruction/live_scans/" + clean_name + "/session_" + ts);
        _smart_session_name = clean_name;
    }
    _scan_has_mesh = false;
    _viewport_3d->clearMesh();
    _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::LivePointCloud);
    if (_lbl_saved_mesh_path) {
        _lbl_saved_mesh_path->setText("📁 Sẽ lưu vào: output/3d_reconstruction/live_scans/" + clean_name + "/");
        _lbl_saved_mesh_path->setToolTip(session_dir);
    }

    const int pass = _smart_scanner.activePass();
    _smart_scanner.startCapture(pass, session_dir.toStdString(), _latest_frame.intrinsics);
    if (_btn_smart_pass1) {
        _btn_smart_pass1->setText(QString("⏸ Tạm Dừng (Đang Quét L%1)").arg(pass));
        _btn_smart_pass1->setStyleSheet("QPushButton { background:#d97706; border-color:#f59e0b; color:white; min-height:30px; font-weight:700; }");
    }
    appendLog(QString("✨ Bắt đầu Auto-Snap Lượt %1 vào %2").arg(pass).arg(session_dir));
}

void Zero2CADMainWindow::onSmartManualSnapClicked() {
    if (_edit_live_scan_name) _edit_live_scan_name->clearFocus();
    setFocus();
    if (!_sensor || !_sensor->isOpen() || !_latest_frame.valid()) {
        QMessageBox::information(this, "Chưa có Camera", "Hãy mở Camera RealSense / nguồn RGB-D trước!");
        return;
    }
    const QString clean_name = sanitizeScanName(_edit_live_scan_name->text());
    if (_scan_has_mesh) {
        _smart_scanner.reset();
        _scan_has_mesh = false;
    }
    if (_smart_scanner.sessionDir().empty()) {
        const QString ts = QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
        const QString session_dir = outputSubdir("3d_reconstruction/live_scans/" + clean_name + "/session_" + ts);
        _smart_session_name = clean_name;
        _smart_scanner.startCapture(_smart_scanner.activePass(), session_dir.toStdString(), _latest_frame.intrinsics);
        _smart_scanner.pauseCapture();
    }
    _smart_scanner.requestManualSnap();
    submitAsyncInference(_latest_frame, false, true);
}

void Zero2CADMainWindow::onSmartSnapModeChanged(int) {
    if (_edit_live_scan_name) _edit_live_scan_name->clearFocus();
    setFocus();
    const bool manual_mode = (_combo_snap_mode && _combo_snap_mode->currentData().toString() == "manual");
    if (manual_mode) {
        _smart_scanner.pauseCapture();
        if (_btn_smart_pass1) {
            _btn_smart_pass1->setVisible(false);
        }
        if (_btn_smart_snap) {
            _btn_smart_snap->setStyleSheet("QPushButton { background:#0284c7; border-color:#38bdf8; color:white; min-height:30px; font-weight:700; }");
        }
        appendLog("📸 Đã chuyển sang chế độ CHỤP THỦ CÔNG — bấm [Chụp Góc] hoặc phím [C] khi khung hình báo xanh.");
    } else {
        if (_btn_smart_pass1) {
            _btn_smart_pass1->setVisible(true);
            _btn_smart_pass1->setText(QString("▶ Bắt Đầu Quét (L%1)").arg(_smart_scanner.activePass()));
            _btn_smart_pass1->setStyleSheet("QPushButton { background:#2563eb; border-color:#60a5fa; color:white; min-height:30px; font-weight:700; }");
        }
        if (_btn_smart_snap) {
            _btn_smart_snap->setStyleSheet("QPushButton { min-height:30px; }");
        }
        appendLog("🤖 Đã chuyển sang chế độ TỰ ĐỘNG CHỤP (giữ yên tay & đủ điểm 3D).");
    }
    if (_latest_frame.valid()) {
        submitAsyncInference(_latest_frame, false, true);
    }
}

void Zero2CADMainWindow::onSmartUndoLastSnapClicked() {
    if (_smart_scanner.undoLastSnap()) {
        _latest_smart_status.total_count = _smart_scanner.totalSnapped();
        _latest_smart_status.pass1_count = _smart_scanner.passCount(1);
        _latest_smart_status.pass2_count = _smart_scanner.passCount(2);
        appendLog(QString("↩ Đã xóa góc chụp cuối cùng (còn %1 góc: L1=%2 | L2=%3).")
                      .arg(_smart_scanner.totalSnapped())
                      .arg(_smart_scanner.passCount(1))
                      .arg(_smart_scanner.passCount(2)));
        if (_latest_frame.valid()) {
            submitAsyncInference(_latest_frame, false, true);
        } else {
            refreshDisplayViews();
        }
    } else {
        appendLog("⚪ Chưa có góc nào để hoàn tác.");
    }
}

void Zero2CADMainWindow::onSmartSwitchPass2Clicked() {
    if (_edit_live_scan_name) _edit_live_scan_name->clearFocus();
    setFocus();
    if (!_sensor || !_sensor->isOpen() || !_latest_frame.valid()) {
        QMessageBox::information(this, "Chưa có Camera", "Hãy mở Camera RealSense trước!");
        return;
    }
    QString session_dir = QString::fromStdString(_smart_scanner.sessionDir());
    if (session_dir.isEmpty()) {
        const QString clean_name = sanitizeScanName(_edit_live_scan_name->text());
        const QString ts = QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
        session_dir = outputSubdir("3d_reconstruction/live_scans/" + clean_name + "/session_" + ts);
        _smart_session_name = clean_name;
    }
    const bool manual_mode = (_combo_snap_mode && _combo_snap_mode->currentData().toString() == "manual");
    _smart_scanner.switchPass(2);
    _smart_scanner.startCapture(2, session_dir.toStdString(), _latest_frame.intrinsics);
    if (manual_mode) {
        _smart_scanner.pauseCapture();
        appendLog("🔄 Đã chuyển sang LƯỢT 2 (Lật đáy — Thủ công): Lật ngửa vật rồi bấm [📸 Chụp Góc / phím C] thêm 2–6 góc đáy!");
    } else {
        if (_btn_smart_pass1) {
            _btn_smart_pass1->setText("⏸ Tạm Dừng (Đang Quét L2)");
            _btn_smart_pass1->setStyleSheet("QPushButton { background:#d97706; border-color:#f59e0b; color:white; min-height:30px; font-weight:700; }");
        }
        appendLog("🔄 Đã chuyển sang LƯỢT 2 (Lật đáy): Lật ngửa vật (trên bàn hoặc cầm tay soi mặt đáy), máy tự chụp thêm góc sạch!");
    }
}

void Zero2CADMainWindow::onSmartBuildMeshClicked() {
    if (_smart_build_proc && _smart_build_proc->state() != QProcess::NotRunning) {
        _smart_build_proc->kill();
        if (_btn_smart_build) _btn_smart_build->setText("💎 Ghép && Đúc Mesh 3D");
        if (_bar_smart_build) _bar_smart_build->hide();
        appendLog("⏹ Đã hủy tiến trình ghép Mesh 6 mặt.");
        return;
    }

    _smart_scanner.pauseCapture();
    if (_btn_smart_pass1) {
        _btn_smart_pass1->setText(QString("▶ Tiếp Tục Quét (L%1)").arg(_smart_scanner.activePass()));
        _btn_smart_pass1->setStyleSheet("QPushButton { background:#2563eb; border-color:#60a5fa; color:white; min-height:30px; font-weight:700; }");
    }

    const QString session_dir = QString::fromStdString(_smart_scanner.sessionDir());
    if (session_dir.isEmpty() || _smart_scanner.totalSnapped() < 2) {
        QMessageBox::information(this, "Chưa đủ góc chụp", "Hãy bấm [▶ Bắt Đầu Quét (L1)] (hoặc [📸 Chụp Góc]) để thu ít nhất 2–4 góc trước khi đúc Mesh!");
        return;
    }
    if (_latest_smart_status.total_count >= 2 && !_latest_smart_status.ready_to_build && _latest_smart_status.readiness_pct < 55) {
        const auto ans = QMessageBox::question(
            this,
            "Chưa đủ độ phủ điểm 3D",
            QString("Độ đủ điểm 3D hiện mới đạt %1% (L1: %2 hướng khác nhau, L2: %3 góc đáy, tổng %4k điểm 3D).\n"
                    "Dựng ngay có thể bị thiếu mặt sau hoặc mặt đáy.\n\nBạn có muốn vẫn đúc thử ngay không?")
                .arg(_latest_smart_status.readiness_pct)
                .arg(_latest_smart_status.distinct_views_p1)
                .arg(_latest_smart_status.distinct_views_p2)
                .arg(_latest_smart_status.total_valid_3d_pts / 1000.0, 0, 'f', 1),
            QMessageBox::Yes | QMessageBox::No,
            QMessageBox::No);
        if (ans != QMessageBox::Yes) {
            return;
        }
    }

    const QString script = resolveProjectRoot() + "/python/reconstruction/smart_multiview_builder.py";
    const QString name = sanitizeScanName(_edit_live_scan_name->text());
    QString ts = QFileInfo(session_dir).fileName();
    if (ts.startsWith("session_")) ts = ts.mid(8);
    if (ts.isEmpty()) ts = QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");

    const QString out_dir = outputSubdir("3d_reconstruction/live_scans/" + name);
    const QString out_ply = out_dir + "/" + name + "_" + ts + "_mesh.ply";
    const QString report_json = out_dir + "/smart_scan_report_" + ts + ".json";

    auto* proc = new QProcess(this);
    _smart_build_proc = proc;
    proc->setWorkingDirectory(resolveProjectRoot());
    proc->setProcessChannelMode(QProcess::MergedChannels);
    if (_btn_smart_build) _btn_smart_build->setText("⏹ Dừng Ghép Mesh");
    if (_bar_smart_build) {
        _bar_smart_build->setRange(0, 0);
        _bar_smart_build->show();
    }
    if (_lbl_live_scan_hint) _lbl_live_scan_hint->setText("⚙ Đang chạy SAM2 + LightGlue + Pose Graph + TSDF (< 2 GB VRAM)...");

    connect(proc, &QProcess::readyReadStandardOutput, this, [this, proc] {
        const QString out = QString::fromUtf8(proc->readAllStandardOutput());
        for (const QString& line : out.split('\n', Qt::SkipEmptyParts)) appendLog("[Smart3D] " + line.trimmed());
    });
    connect(proc, &QProcess::errorOccurred, this, [this, proc](QProcess::ProcessError err) {
        appendLog("⚠ Lỗi tiến trình smart_multiview_builder (" + QString::number(static_cast<int>(err)) + "): " + proc->errorString());
        if (err == QProcess::FailedToStart) {
            if (_btn_smart_build) _btn_smart_build->setText("💎 Ghép && Đúc Mesh 3D");
            if (_bar_smart_build) _bar_smart_build->hide();
            if (_lbl_live_scan_hint) {
                _lbl_live_scan_hint->setStyleSheet("color:#fbbf24; font-size:11px; font-weight:600;");
                _lbl_live_scan_hint->setText("⚠ Không khởi chạy được Python (" + proc->errorString() + ").");
            }
            if (_smart_build_proc == proc) _smart_build_proc = nullptr;
            proc->deleteLater();
        }
    });
    connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this, proc, out_ply, report_json, session_dir, name](int code, QProcess::ExitStatus) {
                if (_btn_smart_build) _btn_smart_build->setText("💎 Ghép && Đúc Mesh 3D");
                if (_bar_smart_build) _bar_smart_build->hide();
                if (code == 0 && QFileInfo::exists(out_ply)) {
                    QString q_status, q_reasons, q_prov;
                    readSmartReportQuality(report_json, q_status, q_reasons, &q_prov);
                    const bool is_complete = (q_status == "complete");
                    const bool is_partial = (q_status == "partial");

                    _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
                    _viewport_3d->loadMeshFile(out_ply);
                    populateOfflineMeshesList(is_complete ? out_ply : QString());

                    if (is_complete) {
                        const QString session_ply = session_dir + "/mesh.ply";
                        if (QFileInfo::exists(session_ply)) QFile::remove(session_ply);
                        QFile::copy(out_ply, session_ply);

                        _current_mesh_path = out_ply;
                        _scan_has_mesh = true;
                        _edit_train_name->setText(name);
                        populateCadFilesList(out_ply);
                        if (_lbl_saved_mesh_path) {
                            const QString rel = QDir(resolveProjectRoot()).relativeFilePath(out_ply);
                            _lbl_saved_mesh_path->setText("💾 Đã lưu: " + (rel.startsWith("..") ? out_ply : rel));
                            _lbl_saved_mesh_path->setToolTip(q_prov.isEmpty() ? out_ply : (out_ply + "\n" + q_prov));
                        }
                        if (_lbl_live_scan_hint) {
                            _lbl_live_scan_hint->setStyleSheet("color:#4ade80; font-size:11px; font-weight:700;");
                            const QString prov_suffix = q_prov.isEmpty() ? QString() : (" — " + q_prov);
                            _lbl_live_scan_hint->setText(
                                "🎉 Hoàn tất Mesh chuẩn tâm OBB" + prov_suffix + ". Sẵn sàng chuẩn hóa CAD hoặc Train AI.");
                        }
                        appendLog("🎉 Đúc Mesh hoàn tất" + (q_prov.isEmpty() ? QString() : (" [" + q_prov + "]")) + ": " + out_ply);
                    } else if (is_partial) {
                        _scan_has_mesh = false;
                        _current_mesh_path.clear();
                        if (_lbl_saved_mesh_path) {
                            const QString rel = QDir(resolveProjectRoot()).relativeFilePath(out_ply);
                            _lbl_saved_mesh_path->setText("⚠ [PARTIAL] " + (rel.startsWith("..") ? out_ply : rel));
                            QString tip = out_ply + "\nLý do: " + q_reasons;
                            if (!q_prov.isEmpty()) tip += "\n" + q_prov;
                            _lbl_saved_mesh_path->setToolTip(tip);
                        }
                        if (_lbl_live_scan_hint) {
                            _lbl_live_scan_hint->setStyleSheet("color:#fbbf24; font-size:11px; font-weight:700;");
                            const QString reason_txt = q_reasons.isEmpty() ? QString("thiếu độ phủ hoặc mesh hở") : q_reasons;
                            _lbl_live_scan_hint->setText(
                                "⚠ Mesh PARTIAL (" + reason_txt + "): chỉ xem trước, chưa đánh dấu hoàn tất. Hãy chụp thêm góc chồng lấn.");
                        }
                        appendLog("⚠ Mesh chỉ đạt mức PARTIAL (" + q_reasons + ")"
                                  + (q_prov.isEmpty() ? QString() : (" [" + q_prov + "]"))
                                  + " — không đánh dấu hoàn tất: " + out_ply);
                    } else {
                        _scan_has_mesh = false;
                        _current_mesh_path.clear();
                        if (_lbl_live_scan_hint) {
                            _lbl_live_scan_hint->setStyleSheet("color:#fbbf24; font-size:11px; font-weight:700;");
                            _lbl_live_scan_hint->setText(
                                "⚠ Không xác minh được quality_status từ báo cáo (" + q_status + ") — chưa đánh dấu hoàn tất.");
                        }
                        appendLog("⚠ Thiếu hoặc không hợp lệ smart_scan_report (" + report_json + "): status=" + q_status);
                    }
                } else {
                    if (_lbl_live_scan_hint) {
                        _lbl_live_scan_hint->setStyleSheet("color:#fbbf24; font-size:11px; font-weight:600;");
                        _lbl_live_scan_hint->setText("⚠ Ghép Mesh chưa thành công — hãy mở Nhật ký xem chi tiết hoặc chụp thêm góc chồng lấn.");
                    }
                    appendLog("⚠ smart_multiview_builder kết thúc với mã " + QString::number(code));
                }
                if (_smart_build_proc == proc) _smart_build_proc = nullptr;
                proc->deleteLater();
            });

    appendLog(QString("💎 Bắt đầu ghép %1 góc (L1=%2, L2=%3) -> %4")
                  .arg(_smart_scanner.totalSnapped())
                  .arg(_smart_scanner.passCount(1))
                  .arg(_smart_scanner.passCount(2))
                  .arg(out_ply));
    _smart_build_proc->start(
        resolvePythonBin(),
        {script, session_dir, "--output", out_ply, "--voxel", "0.0018", "--max-keyframes", "30", "--report", report_json});
}

void Zero2CADMainWindow::onSmartResetClicked() {
    if (_smart_build_proc && _smart_build_proc->state() != QProcess::NotRunning) {
        _smart_build_proc->kill();
    }
    _smart_scanner.reset();
    _smart_session_name.clear();
    _latest_smart_status = SmartFrameStatus();
    _smart_use_roi_hint = false;
    if (_btn_clear_roi) _btn_clear_roi->hide();

    _scene_mgr.clearModelFreeObjects();
    _worker_seen_mesh_rev.store(0);
    _render_snap.has_active_free = false;
    _render_snap.free_entities.clear();
    _render_snap.combined_fg_mask.release();
    _latest_poses.clear();
    _scan_has_mesh = false;
    _viewport_3d->clearMesh();
    _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::LivePointCloud);
    if (_latest_frame.valid()) {
        _viewport_3d->updatePointCloudFromRgbd(_latest_frame, 2);
        _viewport_3d->autoCenter();
    }
    if (_btn_smart_pass1) {
        const bool manual_mode = (_combo_snap_mode && _combo_snap_mode->currentData().toString() == "manual");
        _btn_smart_pass1->setVisible(!manual_mode);
        _btn_smart_pass1->setText("▶ Bắt Đầu Quét (L1)");
        _btn_smart_pass1->setStyleSheet("QPushButton { background:#2563eb; border-color:#60a5fa; color:white; min-height:30px; font-weight:700; }");
    }
    if (_bar_live_cov) {
        _bar_live_cov->setRange(0, 100);
        _bar_live_cov->setValue(0);
        _bar_live_cov->setFormat("Đủ điểm 3D: 0% • L1:0 hướng | L2:0 đáy");
        _bar_live_cov->setStyleSheet(
            "QProgressBar { background:#0f172a; border:1px solid #334155; border-radius:4px; text-align:center; color:#f8fafc; font-weight:700; min-height:20px; }"
            "QProgressBar::chunk { background:#f59e0b; border-radius:3px; }");
    }
    if (_lbl_live_frame_quality) {
        _lbl_live_frame_quality->setText("⚪ Khung hình: Chưa thấy vật thể ở vùng trung tâm");
        _lbl_live_frame_quality->setStyleSheet(
            "background:#0f172a; border:1px solid #334155; border-radius:4px; "
            "padding:4px 6px; color:#cbd5e1; font-size:11px; font-weight:600;");
    }
    if (_lbl_live_scan_hint) {
        _lbl_live_scan_hint->setText("⚪ Đặt vật trước camera — khung xanh tự bắt vật ở giữa.");
    }
    if (_lbl_saved_mesh_path) {
        _lbl_saved_mesh_path->setText("📁 Nơi lưu mặc định: output/3d_reconstruction/live_scans/<tên>/");
        _lbl_saved_mesh_path->setToolTip("");
    }
    refreshDisplayViews();
    appendLog("↺ Đã đặt lại phiên Quét Tự Động.");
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
        QMessageBox::information(this, "Chưa có bản ghi", "Hãy quay một Dataset (🔴 Quay) hoặc chọn thư mục trong output/3d_reconstruction/recordings/ trước!");
        return;
    }

    const QString mode = _combo_offline_mode->currentData().toString();
    const QString rec_name = QFileInfo(rec_dir).fileName();
    const QString sfm_out_dir = outputSubdir("3d_reconstruction/offline_sfm/" + rec_name);
    const QString ts = QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
    const QString out_ply = sfm_out_dir + (mode == "smart_multiview" ? "/smart_mesh_" : "/mesh_") + ts + ".ply";
    const QString report_path = sfm_out_dir + (mode == "smart_multiview" ? "/smart_report.json" : "/tracking_report.json");

    QStringList args;
    if (mode == "smart_multiview") {
        const QString script = resolveProjectRoot() + "/python/reconstruction/smart_multiview_builder.py";
        args = QStringList{script, rec_dir, "--output", out_ply, "--voxel", "0.0018", "--max-keyframes", "24", "--report", report_path};
    } else {
        const QString script = resolveProjectRoot() + "/python/reconstruction/slam_object_builder.py";
        const bool is_turntable = (mode == "turntable");
        args = QStringList{
            script, rec_dir,
            "--output", out_ply,
            "--voxel", "0.002",
            "--depth-filter", "strict",
            "--max-views", is_turntable ? "48" : "260",
            "--smooth-iters", is_turntable ? "6" : "20",
            "--max-input-frames", "1000",
            "--tracking-report", report_path
        };
        const QString prompt = _edit_offline_prompt->text().trimmed();
        if (!prompt.isEmpty()) args << "--prompt" << prompt;
        if (is_turntable) {
            args << "--manual-turntable"
                 << "--turntable-yaw-mode" << "tracked"
                 << "--turntable-max-tracking-frames" << "120";
        } else if (mode == "in_hand") {
            args << "--in-hand" << "--pose-backend" << "sfm";
        } else {
            args << "--pose-backend" << "sfm";
        }
        args << "--depth-refiner" << (_chk_offline_promptda->isChecked() ? "promptda" : "none");
    }

    auto* proc = new QProcess(this);
    _offline_recon_proc = proc;
    proc->setWorkingDirectory(resolveProjectRoot());
    proc->setProcessChannelMode(QProcess::MergedChannels);
    _btn_offline_run->setText("⏹ Dừng Tiến Trình Dựng Mesh");
    _bar_offline_prog->setRange(0, 0);
    _bar_offline_prog->show();

    connect(proc, &QProcess::readyReadStandardOutput, this, [this, proc] {
        const QString out = QString::fromUtf8(proc->readAllStandardOutput());
        for (const QString& line : out.split('\n', Qt::SkipEmptyParts)) appendLog("[SfM] " + line.trimmed());
    });
    connect(proc, &QProcess::errorOccurred, this, [this, proc](QProcess::ProcessError err) {
        appendLog("⚠ Lỗi tiến trình dựng Mesh Offline (" + QString::number(static_cast<int>(err)) + "): " + proc->errorString());
        if (err == QProcess::FailedToStart) {
            _btn_offline_run->setText("🚀 Dựng Mesh Độ Chính Xác Cao");
            _bar_offline_prog->hide();
            if (_offline_recon_proc == proc) _offline_recon_proc = nullptr;
            proc->deleteLater();
        }
    });
    connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this, proc, out_ply, report_path](int code, QProcess::ExitStatus) {
                _btn_offline_run->setText("🚀 Dựng Mesh Độ Chính Xác Cao");
                _bar_offline_prog->hide();
                if (code == 0 && QFileInfo::exists(out_ply)) {
                    QString q_status, q_reasons, q_prov;
                    readSmartReportQuality(report_path, q_status, q_reasons, &q_prov);
                    const bool is_complete = (q_status == "complete");
                    _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
                    _viewport_3d->loadMeshFile(out_ply);
                    populateOfflineMeshesList();
                    if (is_complete) {
                        _current_mesh_path = out_ply;
                        _scan_has_mesh = true;
                        populateCadFilesList();
                        appendLog("🎉 Dựng Mesh Offline hoàn tất"
                                  + (q_prov.isEmpty() ? QString() : (" [" + q_prov + "]")) + ": " + out_ply);
                    } else if (q_status == "partial") {
                        _scan_has_mesh = false;
                        _current_mesh_path.clear();
                        appendLog("⚠ Dựng Mesh Offline đạt mức PARTIAL (" + q_reasons + ")"
                                  + (q_prov.isEmpty() ? QString() : (" [" + q_prov + "]"))
                                  + " — chỉ xem trước, chưa đánh dấu hoàn tất: " + out_ply);
                    } else {
                        _scan_has_mesh = false;
                        _current_mesh_path.clear();
                        appendLog("⚠ Không xác minh được quality_status từ báo cáo (" + report_path + "): status=" + q_status);
                    }
                } else if (code != 0) {
                    appendLog("⚠ Dựng Mesh Offline kết thúc với mã " + QString::number(code) + " (mở Nhật ký để xem chi tiết).");
                } else {
                    appendLog("⚠ Không tìm thấy file đầu ra: " + out_ply);
                }
                if (_offline_recon_proc == proc) _offline_recon_proc = nullptr;
                proc->deleteLater();
            });

    appendLog("🚀 Khởi chạy Pipeline Dựng Mesh Offline v2.0 trên: " + rec_dir);
    _offline_recon_proc->start(resolvePythonBin(), args);
}

void Zero2CADMainWindow::onOfflineMeshListClicked(QListWidgetItem* item) {
    if (!item) return;
    const QString path = item->data(Qt::UserRole).toString();
    if (!QFileInfo::exists(path)) {
        appendLog("⚠ Không tìm thấy file Mesh: " + path);
        return;
    }
    _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
    if (_viewport_3d->loadMeshFile(path)) {
        _current_mesh_path = path;
        _scan_has_mesh = true;
        QString base = QFileInfo(path).completeBaseName();
        base.remove("_mesh");
        base.remove("_cad");
        if (_edit_live_scan_name) _edit_live_scan_name->setText(base);
        if (_edit_train_name) _edit_train_name->setText(base);
        appendLog("🧱 Đã mở Mesh 3D: " + path);
    } else {
        appendLog("⚠ Không thể nạp Mesh 3D: " + path);
    }
}

void Zero2CADMainWindow::onOpenScanMeshClicked() {
    const QString start_dir = outputSubdir("3d_reconstruction");
    const QString path = QFileDialog::getOpenFileName(
        this, "Mở Mesh 3D đã xuất (.ply / .obj / .stl)", start_dir,
        "3D Mesh (*.ply *.PLY *.obj *.OBJ *.stl *.STL)");
    if (path.isEmpty()) return;

    _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
    if (_viewport_3d->loadMeshFile(path)) {
        _current_mesh_path = path;
        _scan_has_mesh = true;
        QString base = QFileInfo(path).completeBaseName();
        base.remove("_mesh");
        base.remove("_cad");
        if (_edit_live_scan_name) _edit_live_scan_name->setText(base);
        if (_edit_train_name) _edit_train_name->setText(base);
        appendLog("🧱 Đã mở Mesh 3D: " + path);
    }
}

void Zero2CADMainWindow::onClearViewportMeshClicked() {
    if (_viewport_3d) {
        _viewport_3d->clearMesh();
        _viewport_3d->clearPoseInspectionOverlay();
        _viewport_3d->setEraserMode(false);
    }
    if (_btn_vp_eraser) {
        QSignalBlocker b(_btn_vp_eraser);
        _btn_vp_eraser->setChecked(false);
    }
    if (_btn_region_colors) {
        QSignalBlocker b(_btn_region_colors);
        _btn_region_colors->setChecked(false);
    }
    _current_mesh_path.clear();
    _scan_has_mesh = false;
    if (_list_offline_meshes) _list_offline_meshes->clearSelection();
    if (_list_cad) _list_cad->clearSelection();

    if ((_mode == ModeScan3D || _mode == ModePoint2Pose) && !_scene_mgr.hasActiveModelFreeObject() && _viewport_3d) {
        _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::LivePointCloud);
        if (_latest_frame.valid()) {
            _viewport_3d->updatePointCloudFromRgbd(_latest_frame, 2);
            _viewport_3d->autoCenter();
        }
    }
    appendLog("🗑 Đã xóa lưới khỏi khung nhìn 3D.");
}

void Zero2CADMainWindow::onRunCadPostprocessClicked() {
    if (!_viewport_3d->hasMesh()) {
        QMessageBox::information(this, "Chưa có Mesh", "Hãy mở hoặc quét một Mesh 3D trước!");
        return;
    }
    const QString pp_dir = outputSubdir("3d_reconstruction/cad_postprocess");
    if (_current_mesh_path.isEmpty()) {
        _current_mesh_path = pp_dir + "/temp_scan_mesh.ply";
    }
    _viewport_3d->savePlyFile(_current_mesh_path);
    const QFileInfo fi(_current_mesh_path);
    const QString out_ply = pp_dir + "/" + fi.completeBaseName() + "_cad.ply";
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
    connect(proc, &QProcess::errorOccurred, this, [this, proc](QProcess::ProcessError err) {
        appendLog("⚠ Lỗi tiến trình hậu xử lý CAD (" + QString::number(static_cast<int>(err)) + "): " + proc->errorString());
        if (err == QProcess::FailedToStart) {
            _btn_postprocess_cad->setEnabled(true);
            _btn_postprocess_cad->setText("✨ Làm Mịn && Sắc Cạnh Chuẩn CAD");
            proc->deleteLater();
        }
    });
    connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this, proc, out_ply](int code, QProcess::ExitStatus) {
                _btn_postprocess_cad->setEnabled(true);
                _btn_postprocess_cad->setText("✨ Làm Mịn && Sắc Cạnh Chuẩn CAD");
                if (code == 0 && QFileInfo::exists(out_ply)) {
                    _current_mesh_path = out_ply;
                    _scan_has_mesh = true;
                    if (_chk_pp_crystallize && _chk_pp_crystallize->isChecked()) {
                        runAsynccrystallizeOnMesh(out_ply, false);
                    } else {
                        _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
                        _viewport_3d->loadMeshFile(out_ply);
                        appendLog("✨ Đã chuẩn hóa hình học Mesh → CAD thành công: " + out_ply);
                    }
                    populateOfflineMeshesList();
                    populateCadFilesList();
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
    if (!p.isEmpty()) {
        _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
        if (_viewport_3d->loadMeshFile(p)) {
            _current_mesh_path = p;
            QString base = QFileInfo(p).completeBaseName();
            base.remove("_mesh");
            base.remove("_cad");
            _edit_train_name->setText(base);
        }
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

    const QString out_dir = outputSubdir("cad2pose/cad_assets/" + name);
    const QString ply = out_dir + "/" + name + "_mesh.ply";
    _viewport_3d->savePlyFile(ply);
    _current_mesh_path = ply;
    populateCadFilesList();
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
    const QString cad_out_root = outputSubdir("cad2pose");
    const QString out_dir = outputSubdir("cad2pose/cad_assets/" + name);
    const QString saved_ply = out_dir + "/" + name + "_mesh.ply";
    _viewport_3d->savePlyFile(saved_ply);
    _current_mesh_path = saved_ply;

    const QString script = resolveProjectRoot() + "/python/packaging/one_click_cad_to_onnx.py";
    const QString expected_onnx = cad_out_root + "/onnx_models/" + name + ".onnx";

    QStringList args = {
        script,
        "--mesh", saved_ply,
        "--name", name,
        "--output-root", cad_out_root,
        "--epochs", QString::number(_spin_epochs->value()),
        "--samples-per-epoch", QString::number(_spin_samples_ep->value()),
        "--batch-size", QString::number(_spin_batch->value()),
        "--lr", QString::number(_spin_lr->value(), 'f', 4),
        "--symmetry", _selected_symmetry
    };
    if (_chk_skip_train->isChecked()) args << "--skip-train";

    auto* proc = new QProcess(this);
    _train_proc = proc;
    proc->setProcessChannelMode(QProcess::MergedChannels);
    _btn_train_onnx->setText("⏹ Hủy Huấn Luyện");
    _bar_train->setValue(5);
    _bar_train->show();

    connect(proc, &QProcess::readyReadStandardOutput, this, [this, proc] {
        const QString out = QString::fromUtf8(proc->readAllStandardOutput());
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
    connect(proc, &QProcess::errorOccurred, this, [this, proc](QProcess::ProcessError err) {
        appendLog("⚠ Lỗi tiến trình huấn luyện AI (" + QString::number(static_cast<int>(err)) + "): " + proc->errorString());
        if (err == QProcess::FailedToStart) {
            _btn_train_onnx->setText("🚀 Train AI && Đóng Gói .onnx (GPU)");
            _bar_train->hide();
            _lbl_train_metrics->setText("⚠ Không khởi chạy được Python: " + proc->errorString());
            if (_train_proc == proc) _train_proc = nullptr;
            proc->deleteLater();
        }
    });

    connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this, proc, expected_onnx, name](int code, QProcess::ExitStatus) {
                _btn_train_onnx->setText("🚀 Train AI && Đóng Gói .onnx (GPU)");
                if (code == 0 && QFileInfo::exists(expected_onnx)) {
                    _bar_train->setValue(100);
                    _lbl_train_metrics->setText("✅ Hoàn tất! Đã tạo & nạp nóng output/cad2pose/onnx_models/" + name + ".onnx");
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
                if (_train_proc == proc) _train_proc = nullptr;
                proc->deleteLater();
            });

    appendLog(QString("🚀 Bắt đầu Huấn luyện AI 6DoF cho '%1' (%2 epochs)...").arg(name).arg(_spin_epochs->value()));
    _train_proc->start(resolvePythonBin(), args);
}

void Zero2CADMainWindow::onClearCadCacheClicked() {
    const QString name = _edit_train_name->text().trimmed();
    if (name.isEmpty()) return;
    QDir(outputSubdir("cad2pose/training_runs/" + name)).removeRecursively();
    QDir(outputSubdir("cad2pose/rknn_embedded/" + name)).removeRecursively();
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
    const QString eval_dir = outputSubdir("cad2pose/evaluations/" + name);
    const QString ply = eval_dir + "/" + name + "_mesh.ply";
    _viewport_3d->savePlyFile(ply);
    const QString sym = eval_dir + "/" + name + "_symmetry.json";

    _btn_toggle_log->setChecked(true);
    appendLog("🧪 Đang chạy Oracle Sanity Check (ADD-S) & Benchmark FPFH cổ điển cho " + name + "...");
    auto* proc = new QProcess(this);
    proc->setProcessChannelMode(QProcess::MergedChannels);
    connect(proc, &QProcess::readyReadStandardOutput, this, [this, proc] {
        for (const QString& l : QString::fromUtf8(proc->readAllStandardOutput()).split('\n', Qt::SkipEmptyParts)) {
            appendLog(l.trimmed());
        }
    });
    connect(proc, &QProcess::errorOccurred, this, [this, proc](QProcess::ProcessError err) {
        appendLog("⚠ Lỗi tiến trình benchmark CAD (" + QString::number(static_cast<int>(err)) + "): " + proc->errorString());
        if (err == QProcess::FailedToStart) {
            proc->deleteLater();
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
    requestAsyncModelLoad(item->data(Qt::UserRole).toString());
}

void Zero2CADMainWindow::onBrowseExternalOnnxClicked() {
    const QString p = QFileDialog::getOpenFileName(
        this, "Chọn File Model Black-Box (.onnx)", outputSubdir("cad2pose/onnx_models"), "ONNX (*.onnx)");
    if (!p.isEmpty()) {
        populateOnnxModelsList(p);
    }
}

void Zero2CADMainWindow::requestAsyncModelLoad(const QString& path) {
    if (path.isEmpty() || !QFileInfo::exists(path)) return;
    appendLog("⏳ Đang nạp model nền (CUDA/CPU): " + QFileInfo(path).fileName() + "...");
    {
        std::lock_guard<std::mutex> lk(_infer_mtx);
        _pending_onnx_path = path;
        _pending_multi_inst = _chk_multi_inst ? _chk_multi_inst->isChecked() : false;
        _pending_temporal = _chk_temporal_smooth ? _chk_temporal_smooth->isChecked() : true;
        _has_pending_onnx = true;
    }
    _infer_cv.notify_one();
}

void Zero2CADMainWindow::onExportActiveUnknownToCadClicked() {
    if (!_scene_mgr.hasActiveModelFreeObject()) {
        QMessageBox::information(this, "Chưa có vật lạ", "Hãy Click hoặc Kéo khung chọn một vật lạ trên Video trước!");
        return;
    }
    CanonicalMesh cad = _scene_mgr.crystallizeActiveModelFreeMesh();
    if (cad.empty()) {
        QMessageBox::warning(this, "Chưa đủ góc nhìn", "Hãy di chuyển hoặc xoay vật thêm vài góc trước khi kết tinh!");
        return;
    }
    const QString name = _edit_p2p_name->text().trimmed().isEmpty() ? "vat_la_moi" : _edit_p2p_name->text().trimmed();
    const QString dir = outputSubdir("point2pose/tracked_objects/" + name);
    const QString ply = dir + "/" + name + "_mesh.ply";
    cad.saveBinaryPly(ply.toStdString());

    _current_mesh_path = ply;
    _scan_has_mesh = true;
    _edit_train_name->setText(name);
    populateOfflineMeshesList();
    populateCadFilesList();
    _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
    _viewport_3d->setCanonicalMesh(cad, true, true);
    appendLog("💎 Đang kết tinh vật lạ vừa theo dõi sang Bước ② Chuẩn Bị & Train AI: " + ply);
    runAsynccrystallizeOnMesh(ply, true);
}

QString Zero2CADMainWindow::outputSubdir(const QString& rel) const {
    const QString dir = resolveProjectRoot() + "/output/" + rel;
    QDir().mkpath(dir);
    return dir;
}

void Zero2CADMainWindow::ensureOutputDirectories() const {
    static const char* kSubdirs[] = {
        "3d_reconstruction/recordings",
        "3d_reconstruction/snapshots",
        "3d_reconstruction/live_scans",
        "3d_reconstruction/offline_sfm",
        "3d_reconstruction/cad_postprocess",
        "cad2pose/cad_assets",
        "cad2pose/training_runs",
        "cad2pose/onnx_models",
        "cad2pose/rknn_embedded",
        "cad2pose/evaluations",
        "point2pose/tracked_objects",
        "point2pose/screenshots"
    };
    for (const char* s : kSubdirs) {
        outputSubdir(QString::fromLatin1(s));
    }
}

void Zero2CADMainWindow::setActiveSourceBadge(const QString& text, const QColor& accent) {
    _saved_source_badge = text;
    _saved_source_accent = accent;
    if (_video_canvas && !_recorder.isRecording()) {
        _video_canvas->setSourceBadge(text, accent);
    }
}

void Zero2CADMainWindow::updateLiveRecordingIndicator(bool force) {
    if (!_btn_record) return;
    if (!_recorder.isRecording()) {
        _last_rec_badge_frames = -1;
        _btn_record->setText("🔴 Quay");
        _btn_record->setStyleSheet("");
        if (_video_canvas) {
            _video_canvas->setSourceBadge(_saved_source_badge, _saved_source_accent);
        }
        return;
    }

    const int n = _recorder.savedCount();
    if (!force && _last_rec_badge_frames >= 0 && (n - _last_rec_badge_frames) < 3) {
        return;
    }
    _last_rec_badge_frames = n;
    _btn_record->setText(QString("⏹ Dừng (%1f)").arg(n));
    _btn_record->setStyleSheet(
        "QPushButton { background:#dc2626; border-color:#ef4444; color:white; font-weight:800; }");
    if (_video_canvas) {
        _video_canvas->setSourceBadge(QString("● REC %1f").arg(n), QColor(220, 38, 38));
    }
}

void Zero2CADMainWindow::appendLog(const QString& msg) {
    const QString ts = QDateTime::currentDateTime().toString("HH:mm:ss");
    if (_log_console) _log_console->appendPlainText(QString("[%1] %2").arg(ts, msg));
    if (_lbl_footer) _lbl_footer->setText(msg);
}

} // namespace z2c
