#include "Zero2CADMainWindow.h"

#include <QApplication>
#include <QDateTime>
#include <QDir>
#include <QDirIterator>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QImage>
#include <QKeyEvent>
#include <QMessageBox>
#include <QPixmap>
#include <QProcess>
#include <QRegularExpression>
#include <QShortcut>
#include <QStandardPaths>
#include <QVBoxLayout>
#include <opencv2/imgproc.hpp>

namespace z2c {

// ─── InteractiveVideoWidget ─────────────────────────────────────────────────

InteractiveVideoWidget::InteractiveVideoWidget(QWidget* parent) : QLabel(parent) {
    setAlignment(Qt::AlignCenter);
    setMinimumSize(380, 300);
    setMouseTracking(true);
    setStyleSheet("QLabel { background:#080b11; border:1px solid #1e293b; border-radius:8px; color:#64748b; font-size:13px; }");
    setText("Chưa mở nguồn hình ảnh\n\n👉 Bấm nút  [⚡ Chạy Thử Demo Mẫu]  ở góc trên bên trái\nhoặc chọn Camera / Video .bag ở thanh trên cùng!");
    _rubber_band = new QRubberBand(QRubberBand::Rectangle, this);
}

void InteractiveVideoWidget::setSelectionEnabled(bool en) {
    _selection_enabled = en;
    setCursor(en ? Qt::CrossCursor : Qt::ArrowCursor);
    if (!en && _rubber_band) _rubber_band->hide();
}

bool InteractiveVideoWidget::mapWidgetToImage(const QPoint& wp, QPoint& out_ip) const {
    const QPixmap pm = pixmap(Qt::ReturnByValue);
    if (pm.isNull() || _frame_w <= 0 || _frame_h <= 0) return false;
    const QSize pm_sz = pm.size();
    const int ox = (width() - pm_sz.width()) / 2;
    const int oy = (height() - pm_sz.height()) / 2;
    const int lx = std::clamp(wp.x() - ox, 0, std::max(0, pm_sz.width() - 1));
    const int ly = std::clamp(wp.y() - oy, 0, std::max(0, pm_sz.height() - 1));
    if (wp.x() < ox || wp.x() >= ox + pm_sz.width() || wp.y() < oy || wp.y() >= oy + pm_sz.height()) {
        return false;
    }
    out_ip = QPoint(lx * _frame_w / std::max(1, pm_sz.width()),
                    ly * _frame_h / std::max(1, pm_sz.height()));
    return true;
}

void InteractiveVideoWidget::mousePressEvent(QMouseEvent* e) {
    if (_selection_enabled && e->button() == Qt::LeftButton) {
        QPoint dummy;
        if (mapWidgetToImage(e->pos(), dummy)) {
            _dragging = true;
            _drag_start = e->pos();
            _rubber_band->setGeometry(QRect(_drag_start, QSize()));
            _rubber_band->show();
            return;
        }
    }
    QLabel::mousePressEvent(e);
}

void InteractiveVideoWidget::mouseMoveEvent(QMouseEvent* e) {
    if (_dragging) {
        _rubber_band->setGeometry(QRect(_drag_start, e->pos()).normalized());
        return;
    }
    QLabel::mouseMoveEvent(e);
}

void InteractiveVideoWidget::mouseReleaseEvent(QMouseEvent* e) {
    if (_dragging && e->button() == Qt::LeftButton) {
        _dragging = false;
        _rubber_band->hide();
        QPoint p0, p1;
        mapWidgetToImage(_drag_start, p0);
        if (!mapWidgetToImage(e->pos(), p1)) p1 = p0;

        const QRect rect = QRect(p0, p1).normalized();
        if (rect.width() >= 16 && rect.height() >= 16) {
            emit boxSelected(rect);
        } else {
            emit pointClicked(p0.x(), p0.y());
        }
        return;
    }
    QLabel::mouseReleaseEvent(e);
}

// ─── Zero2CADMainWindow ─────────────────────────────────────────────────────

Zero2CADMainWindow::Zero2CADMainWindow(QWidget* parent) : QMainWindow(parent) {
    setWindowTitle("Zero2CAD Studio — Quét 3D Vật Mới • Tạo Model AI • Nhận Diện 6DoF");
    resize(1480, 900);

    setupUi();
    populateDiscoveredSources();
    populateDiscoveredCadFiles();
    populateDiscoveredOnnxModels();

    _stream_timer = new QTimer(this);
    _stream_timer->setInterval(30);
    connect(_stream_timer, &QTimer::timeout, this, &Zero2CADMainWindow::onFrameTick);

    // Intuitive keyboard shortcuts
    new QShortcut(QKeySequence(Qt::Key_Space), this, SLOT(onPlayPauseClicked()));
    new QShortcut(QKeySequence::Undo, this, [this] {
        if (_mode == ModeEditAndPack) _viewport_3d->undo();
    });

    // Start in Mode 3 if pre-packaged .onnx models exist, otherwise Mode 1
    switchWorkflowMode(_list_onnx_models->count() > 0 ? ModeRun6DoF : ModeScanUnknown);
}

Zero2CADMainWindow::~Zero2CADMainWindow() {
    if (_recorder.isRecording()) _recorder.stop();
    if (_sensor) _sensor->close();
}

void Zero2CADMainWindow::keyPressEvent(QKeyEvent* e) {
    if (e->key() == Qt::Key_1) switchWorkflowMode(ModeScanUnknown);
    else if (e->key() == Qt::Key_2) switchWorkflowMode(ModeEditAndPack);
    else if (e->key() == Qt::Key_3) switchWorkflowMode(ModeRun6DoF);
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

void Zero2CADMainWindow::setupUi() {
    setStyleSheet(R"(
        QMainWindow, QWidget { background-color:#0b0f17; color:#e2e8f0; font-family:'Inter','Segoe UI',sans-serif; font-size:12px; }
        QGroupBox { background:#111827; border:1px solid #1f2937; border-radius:8px; margin-top:12px; padding:12px 10px 10px 10px; font-weight:bold; color:#93c5fd; }
        QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 6px; background:#0b0f17; }
        QPushButton { background:#1e293b; color:#f8fafc; border:1px solid #334155; border-radius:6px; padding:6px 12px; font-weight:600; min-height:28px; }
        QPushButton:hover { background:#2b3b54; border-color:#60a5fa; }
        QPushButton:disabled { background:#131822; color:#475569; border-color:#1e293b; }
        QComboBox, QLineEdit { background:#0f172a; color:#f8fafc; border:1px solid #334155; border-radius:6px; padding:5px 9px; min-height:28px; }
        QListWidget { background:#0f172a; border:1px solid #1e293b; border-radius:6px; padding:4px; outline:none; }
        QListWidget::item { padding:7px 9px; border-radius:5px; margin-bottom:2px; }
        QListWidget::item:hover { background:#1e293b; }
        QListWidget::item:selected { background:#2563eb; color:white; font-weight:bold; }
        QProgressBar { border:1px solid #334155; border-radius:5px; background:#0f172a; text-align:center; height:20px; font-weight:bold; }
        QProgressBar::chunk { background:#10b981; border-radius:4px; }
    )");

    auto* central = new QWidget(this);
    auto* root_vl = new QVBoxLayout(central);
    root_vl->setContentsMargins(8, 6, 8, 6);
    root_vl->setSpacing(6);

    // ═══ 1. TOP COMMAND & WORKFLOW BAR ══════════════════════════════════════
    auto* top_bar = new QFrame;
    top_bar->setFixedHeight(48);
    top_bar->setStyleSheet("QFrame { background:#111827; border:1px solid #1f2937; border-radius:8px; }");
    auto* top_hl = new QHBoxLayout(top_bar);
    top_hl->setContentsMargins(12, 4, 12, 4);
    top_hl->setSpacing(8);

    auto* brand = new QLabel("◆ Zero2CAD");
    brand->setStyleSheet("font-size:15px; font-weight:900; color:#38bdf8; border:none;");

    auto* btn_demo = new QPushButton("⚡ Chạy Thử Demo Mẫu");
    btn_demo->setToolTip("Tự động nạp Model cốc Hokori + Video thực tế .bag và chạy nhận diện ngay lập tức!");
    btn_demo->setStyleSheet(
        "QPushButton { background:#d97706; border-color:#f59e0b; color:white; font-weight:800; padding:6px 12px; }"
        "QPushButton:hover { background:#f59e0b; }");
    connect(btn_demo, &QPushButton::clicked, this, &Zero2CADMainWindow::onQuickDemoClicked);

    // 3 Clear Step Buttons in the Center
    _mode_btn_group = new QButtonGroup(this);
    _mode_btn_group->setExclusive(true);

    auto makeModeBtn = [&](const QString& text, int id) {
        auto* b = new QPushButton(text);
        b->setCheckable(true);
        b->setMinimumWidth(172);
        b->setStyleSheet(
            "QPushButton { background:#1e293b; color:#cbd5e1; border:1px solid #334155; border-radius:6px; padding:6px 12px; }"
            "QPushButton:checked { background:#2563eb; color:white; border:1px solid #60a5fa; font-weight:800; }");
        _mode_btn_group->addButton(b, id);
        return b;
    };
    _btn_mode_scan = makeModeBtn("① 🎯 Quét Vật Mới", ModeScanUnknown);
    _btn_mode_edit = makeModeBtn("② ✨ Sửa 3D & Tạo Model", ModeEditAndPack);
    _btn_mode_run  = makeModeBtn("③ 🚀 Nhận Diện 6DoF", ModeRun6DoF);
    connect(_mode_btn_group, QOverload<int>::of(&QButtonGroup::idClicked),
            this, &Zero2CADMainWindow::switchWorkflowMode);

    // Right Media Source Selector + Play/Pause + Record
    _combo_sources = new QComboBox;
    _combo_sources->setMinimumWidth(240);
    connect(_combo_sources, QOverload<int>::of(&QComboBox::activated),
            this, &Zero2CADMainWindow::onSourceComboActivated);

    auto* btn_browse_src = new QPushButton("📂");
    btn_browse_src->setFixedWidth(36);
    btn_browse_src->setToolTip("Mở file .bag hoặc thư mục ảnh bên ngoài");
    connect(btn_browse_src, &QPushButton::clicked, this, &Zero2CADMainWindow::onBrowseExternalSourceClicked);

    _btn_play_pause = new QPushButton("⏸ Tạm dừng");
    _btn_play_pause->setEnabled(false);
    _btn_play_pause->setToolTip("Phím tắt: Space");
    connect(_btn_play_pause, &QPushButton::clicked, this, &Zero2CADMainWindow::onPlayPauseClicked);

    _btn_record = new QPushButton("🔴 Quay");
    _btn_record->setEnabled(false);
    connect(_btn_record, &QPushButton::clicked, this, &Zero2CADMainWindow::onRecordToggled);

    top_hl->addWidget(brand);
    top_hl->addWidget(btn_demo);
    top_hl->addStretch(1);
    top_hl->addWidget(_btn_mode_scan);
    top_hl->addWidget(_btn_mode_edit);
    top_hl->addWidget(_btn_mode_run);
    top_hl->addStretch(1);
    top_hl->addWidget(_combo_sources);
    top_hl->addWidget(btn_browse_src);
    top_hl->addWidget(_btn_play_pause);
    top_hl->addWidget(_btn_record);
    root_vl->addWidget(top_bar);

    // ═══ 2. FRIENDLY GUIDED STEP BANNER ═════════════════════════════════════
    _banner_guide = new QLabel;
    _banner_guide->setFixedHeight(32);
    _banner_guide->setStyleSheet(
        "QLabel { background:#172554; color:#dbeafe; border:1px solid #1e40af; border-radius:6px; padding:0 12px; font-weight:600; }");
    root_vl->addWidget(_banner_guide);

    // ═══ 3. WORKSPACE AREA (Adaptive Center Stage | Clean Right Panel) ══════
    auto* work_hl = new QHBoxLayout;
    work_hl->setSpacing(8);

    _center_splitter = new QSplitter(Qt::Horizontal);

    // Left Half of Stage: Video + Optional Depth Map
    _video_panel = new QWidget;
    auto* vp_hl = new QHBoxLayout(_video_panel);
    vp_hl->setContentsMargins(0, 0, 0, 0);
    vp_hl->setSpacing(6);
    _video_view = new InteractiveVideoWidget;
    _depth_view = new QLabel("Bản đồ Chiều sâu");
    _depth_view->setAlignment(Qt::AlignCenter);
    _depth_view->setMinimumWidth(260);
    _depth_view->setStyleSheet("QLabel { background:#080b11; border:1px solid #1e293b; border-radius:8px; color:#64748b; }");
    _depth_view->hide();

    connect(_video_view, &InteractiveVideoWidget::pointClicked, this, &Zero2CADMainWindow::onVideoPointClicked);
    connect(_video_view, &InteractiveVideoWidget::boxSelected, this, &Zero2CADMainWindow::onVideoBoxSelected);

    vp_hl->addWidget(_video_view, 3);
    vp_hl->addWidget(_depth_view, 2);

    // Right Half of Stage: Unified 3D OpenGL Viewport + Clean Toolbar
    _mesh_panel = new QWidget;
    auto* mp_vl = new QVBoxLayout(_mesh_panel);
    mp_vl->setContentsMargins(0, 0, 0, 0);
    mp_vl->setSpacing(4);

    auto* gl_bar = new QHBoxLayout;
    auto makeCamBtn = [&](const QString& txt, int preset) {
        auto* b = new QPushButton(txt);
        b->setFixedHeight(26);
        connect(b, &QPushButton::clicked, this, [this, preset] {
            if (preset == -1) _viewport_3d->autoCenter();
            else _viewport_3d->setViewPreset(preset);
        });
        gl_bar->addWidget(b);
    };
    makeCamBtn("Căn Giữa (C)", -1);
    makeCamBtn("Góc Nghiêng 3D", 4);
    makeCamBtn("Mặt Trước", 2);
    makeCamBtn("Mặt Trên", 1);

    auto* chk_wire = new QCheckBox("Khung dây");
    auto* chk_light = new QCheckBox("Nền sáng");
    _chk_heatmap = new QCheckBox("Tô màu vùng đã quét đủ");
    _chk_heatmap->setChecked(true);
    connect(chk_wire, &QCheckBox::toggled, _viewport_3d, &UnifiedViewport3D::setWireframeMode);
    connect(chk_light, &QCheckBox::toggled, _viewport_3d, &UnifiedViewport3D::setWhiteBackground);

    gl_bar->addSpacing(8);
    gl_bar->addWidget(chk_wire);
    gl_bar->addWidget(chk_light);
    gl_bar->addWidget(_chk_heatmap);
    gl_bar->addStretch(1);

    _viewport_3d = new UnifiedViewport3D;
    connect(_viewport_3d, &UnifiedViewport3D::statusMessage, this, &Zero2CADMainWindow::appendLog);

    mp_vl->addLayout(gl_bar);
    mp_vl->addWidget(_viewport_3d, 1);

    _center_splitter->addWidget(_video_panel);
    _center_splitter->addWidget(_mesh_panel);
    _center_splitter->setSizes({560, 520});
    work_hl->addWidget(_center_splitter, 1);

    // ─── Right Contextual Sidebar (3 Clean Pages) ──────────────────────────
    _side_stack = new QStackedWidget;
    _side_stack->setFixedWidth(360);

    // --- PAGE 1: QUÉT VẬT MỚI (CHƯA CÓ CAD) ---
    auto* page_scan = new QWidget;
    auto* ps_vl = new QVBoxLayout(page_scan);
    ps_vl->setContentsMargins(0, 0, 0, 0);

    auto* grp_scan = new QGroupBox("Quét & Bám Vật Mới (Chưa Cần File CAD)");
    auto* gs_vl = new QVBoxLayout(grp_scan);
    gs_vl->setSpacing(8);

    auto* step_card = new QLabel(
        "1️⃣ Chọn Camera hoặc Video ở góc trên phải.\n"
        "2️⃣ Bấm [Space] tạm dừng hình cho dễ nhìn.\n"
        "3️⃣ Click chuột hoặc Kéo khung quanh vật.\n"
        "4️⃣ Bấm [Space] phát tiếp để đắp lưới 3D!");
    step_card->setWordWrap(true);
    step_card->setStyleSheet("background:#0f172a; border:1px solid #1e293b; border-radius:6px; padding:9px; color:#cbd5e1; line-height:1.4;");
    gs_vl->addWidget(step_card);

    gs_vl->addWidget(new QLabel("Đặt tên cho vật thể này:"));
    _edit_scan_name = new QLineEdit("vat_the_moi");

    _bar_scan_cov = new QProgressBar;
    _bar_scan_cov->setRange(0, 100);
    _bar_scan_cov->setValue(0);
    _bar_scan_cov->setFormat("Độ phủ các góc nhìn: %p%");

    _lbl_scan_hint = new QLabel("⚪ Chưa chọn vật nào trên khung hình.");
    _lbl_scan_hint->setWordWrap(true);
    _lbl_scan_hint->setStyleSheet("color:#fbbf24; font-weight:600; padding:2px;");

    auto* btn_finish_scan = new QPushButton("💎 Hoàn Tất Quét ➜ Sang Sửa 3D & Tạo Model");
    btn_finish_scan->setStyleSheet(
        "QPushButton { background:#059669; border-color:#10b981; color:white; min-height:36px; font-size:13px; }"
        "QPushButton:hover { background:#10b981; }");
    auto* btn_reset_scan = new QPushButton("↺ Bỏ chọn / Quét lại từ đầu");

    gs_vl->addWidget(_edit_scan_name);
    gs_vl->addWidget(_bar_scan_cov);
    gs_vl->addWidget(_lbl_scan_hint);
    gs_vl->addSpacing(4);
    gs_vl->addWidget(btn_finish_scan);
    gs_vl->addWidget(btn_reset_scan);
    ps_vl->addWidget(grp_scan);
    ps_vl->addStretch(1);

    connect(btn_finish_scan, &QPushButton::clicked, this, &Zero2CADMainWindow::onFinishScanToCadClicked);
    connect(btn_reset_scan, &QPushButton::clicked, this, [this] {
        _scene_mgr.clearModelFreeObjects();
        _bar_scan_cov->setValue(0);
        _lbl_scan_hint->setText("⚪ Đã xóa. Hãy Click hoặc Kéo khung chọn vật mới trên Video.");
        renderCurrentFrameToViews();
    });

    // --- PAGE 2: SỬA 3D & ĐÓNG GÓI MODEL AI (.ONNX) ---
    auto* page_edit = new QWidget;
    auto* pe_vl = new QVBoxLayout(page_edit);
    pe_vl->setContentsMargins(0, 0, 0, 0);

    auto* grp_files = new QGroupBox("1. Chọn Nhanh File 3D Có Sẵn (CAD_DATA)");
    auto* gf_vl = new QVBoxLayout(grp_files);
    _list_cad_files = new QListWidget;
    _list_cad_files->setMaximumHeight(180);
    auto* io_hl = new QHBoxLayout;
    auto* btn_open_mesh = new QPushButton("📂 Mở File Khác");
    auto* btn_save_ply  = new QPushButton("💾 Lưu PLY");
    auto* btn_save_obj  = new QPushButton("📤 Xuất OBJ");
    io_hl->addWidget(btn_open_mesh);
    io_hl->addWidget(btn_save_ply);
    io_hl->addWidget(btn_save_obj);
    gf_vl->addWidget(_list_cad_files);
    gf_vl->addLayout(io_hl);
    pe_vl->addWidget(grp_files);

    auto* grp_tools = new QGroupBox("2. Dọn Rác & Làm Sắc Cạnh CAD");
    auto* gt_vl = new QVBoxLayout(grp_tools);
    auto* clean_hl = new QHBoxLayout;
    auto* btn_clean = new QPushButton("🧹 Tự Xóa Vụn Rời");
    _btn_eraser = new QPushButton("✂ Khoanh Tẩy Tay");
    _btn_eraser->setCheckable(true);
    _btn_eraser->setStyleSheet("QPushButton:checked { background:#d97706; border-color:#f59e0b; color:white; }");
    auto* btn_undo = new QPushButton("↩ Hoàn Tác");
    clean_hl->addWidget(btn_clean);
    clean_hl->addWidget(_btn_eraser);
    clean_hl->addWidget(btn_undo);

    _btn_sharpen_cad = new QPushButton("✨ Tự Làm Phẳng Mặt & Sắc Cạnh Cơ Khí");
    _btn_sharpen_cad->setStyleSheet("QPushButton { background:#0f766e; border-color:#14b8a6; min-height:32px; }");
    gt_vl->addLayout(clean_hl);
    gt_vl->addWidget(_btn_sharpen_cad);
    pe_vl->addWidget(grp_tools);

    auto* grp_pack = new QGroupBox("3. Tạo Gói Nhận Diện Tự Chứa (.onnx)");
    auto* gp_vl = new QVBoxLayout(grp_pack);
    _btn_build_onnx = new QPushButton("⚡ 1-Click Tạo Model Nhận Diện (.onnx)");
    _btn_build_onnx->setStyleSheet(
        "QPushButton { background:#4f46e5; border-color:#818cf8; color:white; min-height:38px; font-size:13px; }"
        "QPushButton:hover { background:#6366f1; }");
    _bar_onnx_build = new QProgressBar;
    _bar_onnx_build->setRange(0, 100);
    _bar_onnx_build->setValue(0);
    _bar_onnx_build->hide();
    gp_vl->addWidget(_btn_build_onnx);
    gp_vl->addWidget(_bar_onnx_build);
    pe_vl->addWidget(grp_pack);
    pe_vl->addStretch(1);

    connect(_list_cad_files, &QListWidget::itemClicked, this, &Zero2CADMainWindow::onCadListClicked);
    connect(btn_open_mesh, &QPushButton::clicked, this, &Zero2CADMainWindow::onOpenExternalMeshClicked);
    connect(btn_save_ply, &QPushButton::clicked, this, &Zero2CADMainWindow::onSavePlyClicked);
    connect(btn_save_obj, &QPushButton::clicked, this, &Zero2CADMainWindow::onSaveObjClicked);
    connect(btn_clean, &QPushButton::clicked, _viewport_3d, &UnifiedViewport3D::autoCleanLargestComponent);
    connect(_btn_eraser, &QPushButton::toggled, _viewport_3d, &UnifiedViewport3D::setEraserMode);
    connect(btn_undo, &QPushButton::clicked, _viewport_3d, &UnifiedViewport3D::undo);
    connect(_btn_sharpen_cad, &QPushButton::clicked, this, &Zero2CADMainWindow::onCleanAndSharpenCadClicked);
    connect(_btn_build_onnx, &QPushButton::clicked, this, &Zero2CADMainWindow::onOneClickBuildOnnxClicked);

    // --- PAGE 3: CHẠY NHẬN DIỆN 6DoF TỰ ĐỘNG ---
    auto* page_run = new QWidget;
    auto* pr_vl = new QVBoxLayout(page_run);
    pr_vl->setContentsMargins(0, 0, 0, 0);

    auto* grp_models = new QGroupBox("Chọn Vật Thể Cần Nhận Diện (1-Click Đổi Nóng)");
    auto* gm_vl = new QVBoxLayout(grp_models);
    _list_onnx_models = new QListWidget;
    _list_onnx_models->setMaximumHeight(195);
    auto* btn_browse_onnx = new QPushButton("📂 Nạp file .onnx từ thư mục khác...");
    gm_vl->addWidget(_list_onnx_models);
    gm_vl->addWidget(btn_browse_onnx);
    pr_vl->addWidget(grp_models);

    auto* grp_live_stat = new QGroupBox("Kết Quả Đo Lường 6DoF Thời Gian Thực");
    auto* gls_vl = new QVBoxLayout(grp_live_stat);
    gls_vl->setSpacing(6);

    auto makePill = [](const QString& txt) {
        auto* l = new QLabel(txt);
        l->setStyleSheet("background:#1e293b; color:#cbd5e1; border-radius:5px; padding:6px 10px; font-weight:bold;");
        return l;
    };
    _pill_depth = makePill("⚪ Chiều sâu: Chờ khung hình...");
    _pill_state = makePill("⚪ Trạng thái: Chưa chạy");
    _pill_speed = makePill("⚪ Độ trễ: -- ms");

    _lbl_pose_xyz = new QLabel("X:   ---.- mm\nY:   ---.- mm\nZ:   ---.- mm");
    _lbl_pose_xyz->setStyleSheet("background:#090d16; border:1px solid #1e293b; border-radius:6px; padding:8px; font-family:'JetBrains Mono',monospace; font-size:13px; font-weight:bold; color:#38bdf8;");
    _lbl_pose_rpy = new QLabel("Roll :  ---.-°\nPitch:  ---.-°\nYaw  :  ---.-°");
    _lbl_pose_rpy->setStyleSheet("background:#090d16; border:1px solid #1e293b; border-radius:6px; padding:8px; font-family:'JetBrains Mono',monospace; font-size:13px; font-weight:bold; color:#34d399;");

    auto* pose_grid = new QHBoxLayout;
    pose_grid->addWidget(_lbl_pose_xyz);
    pose_grid->addWidget(_lbl_pose_rpy);

    _chk_multi_obj = new QCheckBox("Nhận diện nhiều vật giống nhau cùng lúc");
    _chk_multi_obj->setChecked(true);
    _chk_smooth_track = new QCheckBox("Bám mượt liên tục theo thời gian (< 12 ms)");
    _chk_smooth_track->setChecked(true);
    _chk_show_depth_map = new QCheckBox("Hiện thêm bản đồ chiều sâu màu cạnh bên");
    _chk_show_depth_map->setChecked(false);

    gls_vl->addWidget(_pill_depth);
    gls_vl->addWidget(_pill_state);
    gls_vl->addWidget(_pill_speed);
    gls_vl->addLayout(pose_grid);
    gls_vl->addWidget(_chk_multi_obj);
    gls_vl->addWidget(_chk_smooth_track);
    gls_vl->addWidget(_chk_show_depth_map);
    pr_vl->addWidget(grp_live_stat);
    pr_vl->addStretch(1);

    connect(_list_onnx_models, &QListWidget::itemClicked, this, &Zero2CADMainWindow::onOnnxModelListClicked);
    connect(btn_browse_onnx, &QPushButton::clicked, this, &Zero2CADMainWindow::onBrowseExternalOnnxClicked);
    connect(_chk_multi_obj, &QCheckBox::toggled, this, [this](bool on) {
        _scene_mgr.cadEstimator().setMultiInstanceMode(on, 4);
    });
    connect(_chk_smooth_track, &QCheckBox::toggled, this, [this](bool on) {
        _scene_mgr.cadEstimator().setTemporalTrackingEnabled(on);
    });
    connect(_chk_show_depth_map, &QCheckBox::toggled, this, [this](bool on) {
        _depth_view->setVisible(on && _mode == ModeRun6DoF);
        renderCurrentFrameToViews();
    });

    _side_stack->addWidget(page_scan);
    _side_stack->addWidget(page_edit);
    _side_stack->addWidget(page_run);
    work_hl->addWidget(_side_stack);
    root_vl->addLayout(work_hl, 1);

    // ═══ 4. COLLAPSIBLE FOOTER BAR (Clean by default!) ══════════════════════
    auto* footer_hl = new QHBoxLayout;
    _btn_toggle_log = new QPushButton("▸ Nhật ký chi tiết");
    _btn_toggle_log->setFixedHeight(24);
    _btn_toggle_log->setCheckable(true);
    _lbl_footer_status = new QLabel("Sẵn sàng • Phím tắt: [1/2/3] Đổi chế độ  |  [Space] Tạm dừng video  |  [C] Căn giữa 3D");
    _lbl_footer_status->setStyleSheet("color:#94a3b8; font-size:11px;");
    footer_hl->addWidget(_btn_toggle_log);
    footer_hl->addSpacing(8);
    footer_hl->addWidget(_lbl_footer_status, 1);
    root_vl->addLayout(footer_hl);

    _log_console = new QPlainTextEdit;
    _log_console->setReadOnly(true);
    _log_console->setFixedHeight(110);
    _log_console->hide();
    connect(_btn_toggle_log, &QPushButton::toggled, this, [this](bool open) {
        _btn_toggle_log->setText(open ? "▾ Ẩn nhật ký" : "▸ Nhật ký chi tiết");
        _log_console->setVisible(open);
    });
    root_vl->addWidget(_log_console);

    setCentralWidget(central);
}

// ─── Auto-Discovery of Local Assets (Zero File-Dialog Hunting!) ─────────────

void Zero2CADMainWindow::populateDiscoveredSources() {
    _combo_sources->clear();
    _combo_sources->addItem("🔌 Chọn Nguồn Hình Ảnh / Video...", "");
    _combo_sources->addItem("📷 Camera Intel RealSense (Trực tiếp)", "LIVE_REALSENSE");

    const QDir root(resolveProjectRoot());
    QDirIterator bag_it(root.absoluteFilePath("data"), QStringList{"*.bag"},
                        QDir::Files, QDirIterator::Subdirectories | QDirIterator::FollowSymlinks);
    QStringList bags;
    while (bag_it.hasNext()) bags << bag_it.next();
    bags.sort();
    for (const QString& bp : bags) {
        _combo_sources->addItem("🎬 Video mẫu: " + QFileInfo(bp).fileName(), "BAG:" + bp);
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

void Zero2CADMainWindow::populateDiscoveredCadFiles() {
    _list_cad_files->clear();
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
        _list_cad_files->addItem(item);
    }
}

void Zero2CADMainWindow::populateDiscoveredOnnxModels(const QString& select_path) {
    _list_onnx_models->clear();
    const QDir models_dir(QDir(resolveProjectRoot()).absoluteFilePath("models"));
    if (!models_dir.exists()) return;

    const QFileInfoList files = models_dir.entryInfoList(QStringList{"*.onnx"}, QDir::Files, QDir::Name);
    int target_row = 0;
    for (const QFileInfo& fi : files) {
        const QString fn = fi.fileName();
        if (fn.contains("backbone") || fn.contains("npu") || fn.contains("fastsam") || fn.contains("dinov2")) {
            continue;
        }
        auto* item = new QListWidgetItem("📦 " + fi.completeBaseName());
        item->setData(Qt::UserRole, fi.absoluteFilePath());
        item->setToolTip(fi.absoluteFilePath());
        _list_onnx_models->addItem(item);
        if (!select_path.isEmpty() && fi.absoluteFilePath() == QFileInfo(select_path).absoluteFilePath()) {
            target_row = _list_onnx_models->count() - 1;
        }
    }

    if (_list_onnx_models->count() > 0) {
        _list_onnx_models->setCurrentRow(target_row);
        loadOnnxModelByPath(_list_onnx_models->item(target_row)->data(Qt::UserRole).toString());
    }
}

// ─── Workflow Mode Switching (Adaptive Center Layout!) ──────────────────────

void Zero2CADMainWindow::switchWorkflowMode(int mode_int) {
    _mode = static_cast<WorkflowMode>(mode_int);
    if (auto* b = _mode_btn_group->button(mode_int)) b->setChecked(true);
    _side_stack->setCurrentIndex(mode_int);

    if (_mode == ModeScanUnknown) {
        _banner_guide->setText("① QUÉT VẬT MỚI: Mở Camera/Video ➜ Bấm [Space] tạm dừng ➜ Click hoặc Kéo khung quanh vật trên Video ➜ Phát tiếp để đắp lưới 3D!");
        _video_panel->show();
        _depth_view->hide();
        _mesh_panel->show();
        _chk_heatmap->show();
        _video_view->setSelectionEnabled(true);
        _viewport_3d->setEraserMode(false);
        _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
        _center_splitter->setSizes({580, 500});
    } else if (_mode == ModeEditAndPack) {
        _banner_guide->setText("② CHỈNH SỬA 3D & TẠO MODEL: Chọn file CAD bên phải (hoặc từ bước 1) ➜ Khoanh tẩy phần thừa / Làm sắc cạnh ➜ Bấm [⚡ 1-Click Tạo Model (.onnx)]!");
        _video_panel->hide(); // Give 100% wide screen to 3D Mesh Editor!
        _mesh_panel->show();
        _chk_heatmap->hide();
        _viewport_3d->setDisplayMode(UnifiedViewport3D::DisplayMode::Mesh3D);
        if (!_viewport_3d->hasMesh() && _list_cad_files->count() > 0) {
            _list_cad_files->setCurrentRow(0);
            onCadListClicked(_list_cad_files->item(0));
        }
    } else {
        _banner_guide->setText("③ NHẬN DIỆN 6DoF TỰ ĐỘNG: Chọn tên vật thể (.onnx) bên phải + Chọn Camera/Video trên thanh đầu trang (hoặc bấm [⚡ Chạy Thử Demo Mẫu])!");
        _video_panel->show();
        _depth_view->setVisible(_chk_show_depth_map->isChecked());
        _mesh_panel->hide(); // Focus full attention on large, crisp 6DoF HUD Video!
        _video_view->setSelectionEnabled(false);
        _viewport_3d->setEraserMode(false);
    }
    renderCurrentFrameToViews();
}

// ─── 1-Click Instant Showcase Demo ──────────────────────────────────────────

void Zero2CADMainWindow::onQuickDemoClicked() {
    switchWorkflowMode(ModeRun6DoF);

    // 1. Prefer Hokori Mug model + its matching recording if present
    int best_model_row = 0;
    for (int i = 0; i < _list_onnx_models->count(); ++i) {
        if (_list_onnx_models->item(i)->text().contains("Hokori", Qt::CaseInsensitive)) {
            best_model_row = i;
            break;
        }
    }
    if (_list_onnx_models->count() > 0) {
        _list_onnx_models->setCurrentRow(best_model_row);
        loadOnnxModelByPath(_list_onnx_models->item(best_model_row)->data(Qt::UserRole).toString());
    }

    int best_bag_idx = -1;
    for (int i = 0; i < _combo_sources->count(); ++i) {
        const QString spec = _combo_sources->itemData(i).toString();
        if (spec.contains("20261118_104237")) {
            best_bag_idx = i;
            break;
        }
        if (best_bag_idx < 0 && spec.startsWith("BAG:")) best_bag_idx = i;
    }

    if (best_bag_idx >= 0) {
        _combo_sources->setCurrentIndex(best_bag_idx);
        openSourceSpec(_combo_sources->itemData(best_bag_idx).toString());
    } else {
        openSourceSpec("LIVE_REALSENSE");
    }
}

// ─── Media & Sensor Control ─────────────────────────────────────────────────

void Zero2CADMainWindow::onSourceComboActivated(int index) {
    const QString spec = _combo_sources->itemData(index).toString();
    if (!spec.isEmpty()) openSourceSpec(spec);
}

void Zero2CADMainWindow::onBrowseExternalSourceClicked() {
    const QString path = QFileDialog::getOpenFileName(
        this, "Mở File Video RealSense (.bag)", resolveProjectRoot(), "RealSense Bag (*.bag)");
    if (path.isEmpty()) return;
    const QString spec = "BAG:" + path;
    _combo_sources->addItem("🎬 " + QFileInfo(path).fileName(), spec);
    _combo_sources->setCurrentIndex(_combo_sources->count() - 1);
    openSourceSpec(spec);
}

bool Zero2CADMainWindow::openSourceSpec(const QString& spec) {
    _stream_timer->stop();
    if (_sensor) _sensor->close();
    _paused = false;

    if (spec == "LIVE_REALSENSE") {
        _sensor = std::make_unique<RealSenseLiveSource>(640, 480, 30, true);
    } else if (spec.startsWith("BAG:")) {
        _sensor = std::make_unique<RealSenseBagSource>(spec.mid(4).toStdString(), false, /*loop=*/true);
    } else if (spec.startsWith("DIR:")) {
        _sensor = std::make_unique<FolderDatasetSource>(spec.mid(4).toStdString(), /*loop=*/true);
    } else {
        return false;
    }

    if (!_sensor->open()) {
        QMessageBox::warning(this, "Không mở được nguồn phát",
                             "Không tìm thấy thiết bị RealSense hoặc tệp dữ liệu bị lỗi.");
        _sensor.reset();
        return false;
    }

    _scene_mgr.cadEstimator().resetTemporalTrack();
    _btn_play_pause->setEnabled(true);
    _btn_play_pause->setText("⏸ Tạm dừng");
    _btn_record->setEnabled(true);
    appendLog("Đang phát: " + QString::fromStdString(_sensor->deviceName()));
    _stream_timer->start();
    return true;
}

void Zero2CADMainWindow::onPlayPauseClicked() {
    if (!_sensor || !_sensor->isOpen()) return;
    _paused = !_paused;
    _btn_play_pause->setText(_paused ? "▶ Tiếp tục" : "⏸ Tạm dừng");
    appendLog(_paused ? "⏸ Đã tạm dừng khung hình (bạn có thể Click/Kéo khung chọn vật ngay lúc này!)."
                      : "▶ Tiếp tục phát luồng RGB-D.");
}

void Zero2CADMainWindow::onRecordToggled() {
    if (_recorder.isRecording()) {
        const int n = _recorder.stop();
        _btn_record->setText("🔴 Quay");
        populateDiscoveredSources();
        appendLog(QString("⏹ Đã lưu %1 khung hình vào %2").arg(n).arg(QString::fromStdString(_recorder.sessionDir())));
    } else if (_sensor && _sensor->isOpen()) {
        const QString dir = resolveProjectRoot() + "/records/scan_" + QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
        if (_recorder.start(dir.toStdString(), _sensor->intrinsics(), 33, 48)) {
            _btn_record->setText("⏹ Dừng Quay");
            appendLog("🔴 Đang ghi dữ liệu vào: " + dir);
        }
    }
}

// ─── Frame Processing & Visual Overlay ──────────────────────────────────────

void Zero2CADMainWindow::onFrameTick() {
    if (_paused || !_sensor || !_sensor->isOpen()) return;

    RgbdFrame frame;
    if (!_sensor->grabFrame(frame) || !frame.valid()) return;
    _latest_frame = frame;
    ++_tick_count;

    if (_recorder.isRecording()) _recorder.enqueue(frame);

    const bool run_cad = (_mode == ModeRun6DoF) && _scene_mgr.hasCadModel();
    _latest_poses = _scene_mgr.processFrame(frame, run_cad);

    renderCurrentFrameToViews();
    if (_mode == ModeRun6DoF && (_tick_count % 2 == 0)) {
        updateStatusPillsAndPoseReadout(_latest_poses);
    }
}

void Zero2CADMainWindow::renderCurrentFrameToViews() {
    if (!_latest_frame.valid() || _latest_frame.rgb.empty()) return;

    cv::Mat vis = _latest_frame.rgb.clone();

    // In Mode 1, blend a crisp translucent emerald mask over the tracked unknown object so user sees exact segmentation!
    if (_mode == ModeScanUnknown) {
        if (auto* ft = _scene_mgr.activeModelFreeTracker()) {
            const cv::Mat& fg = ft->lastForegroundMask();
            if (!fg.empty() && fg.size() == vis.size()) {
                for (int y = 0; y < vis.rows; ++y) {
                    const auto* mr = fg.ptr<uint8_t>(y);
                    auto* vr = vis.ptr<cv::Vec3b>(y);
                    for (int x = 0; x < vis.cols; ++x) {
                        if (mr[x] > 0) {
                            vr[x][0] = static_cast<uint8_t>(vr[x][0] * 0.65 + 140 * 0.35);
                            vr[x][1] = static_cast<uint8_t>(vr[x][1] * 0.65 + 245 * 0.35);
                            vr[x][2] = static_cast<uint8_t>(vr[x][2] * 0.65 + 50 * 0.35);
                        }
                    }
                }
            }
            const int cov_pct = static_cast<int>(std::round(ft->surfaceCoverageRatio() * 100.0f));
            _bar_scan_cov->setValue(cov_pct);
            if (ft->state() == ModelFreeState::OCCLUDED_MEMORY) {
                _lbl_scan_hint->setText("🟡 Vật đang bị che khuất — Đưa vật lại vào khung hình để tự bắt nối tiếp!");
            } else if (cov_pct >= 75) {
                _lbl_scan_hint->setText("🟢 Đã quét rất tốt! Bạn có thể bấm [💎 Hoàn Tất Quét] ngay.");
            } else {
                _lbl_scan_hint->setText(QString("🟢 Đang bám & đắp lưới (%1 góc chuẩn) — Xoay thêm mặt khác để lấp vùng vàng!").arg(ft->fusedKeyframesCount()));
            }
        }
    }

    _scene_mgr.drawSceneOverlay(vis, _latest_poses, _latest_frame.intrinsics);
    if (_paused) {
        cv::putText(vis, "TAM DUNG (Click hoac Keo khung quanh vat)",
                    cv::Point(14, 28), cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(0, 215, 255), 2, cv::LINE_AA);
    }

    if (_video_panel->isVisible()) {
        cv::Mat rgb_disp;
        cv::cvtColor(vis, rgb_disp, cv::COLOR_BGR2RGB);
        _video_view->setFrameSize(rgb_disp.cols, rgb_disp.rows);
        QImage qimg(rgb_disp.data, rgb_disp.cols, rgb_disp.rows, static_cast<int>(rgb_disp.step), QImage::Format_RGB888);
        _video_view->setPixmap(QPixmap::fromImage(qimg).scaled(
            _video_view->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));

        if (_depth_view->isVisible()) {
            cv::Mat d8, turbo, turbo_rgb;
            _latest_frame.depth_z16.convertTo(d8, CV_8U, 255.0 / 2200.0);
            cv::applyColorMap(d8, turbo, cv::COLORMAP_TURBO);
            turbo.setTo(cv::Scalar(12, 15, 22), _latest_frame.depth_z16 == 0);
            cv::cvtColor(turbo, turbo_rgb, cv::COLOR_BGR2RGB);
            QImage dq(turbo_rgb.data, turbo_rgb.cols, turbo_rgb.rows, static_cast<int>(turbo_rgb.step), QImage::Format_RGB888);
            _depth_view->setPixmap(QPixmap::fromImage(dq).scaled(
                _depth_view->size(), Qt::KeepAspectRatio, Qt::FastTransformation));
        }
    }

    if (_mode == ModeScanUnknown && _mesh_panel->isVisible()) {
        if (auto* ft = _scene_mgr.activeModelFreeTracker(); ft && (_tick_count % 5 == 0 || _paused)) {
            CanonicalMesh live = ft->extractLiveMesh(_chk_heatmap->isChecked());
            if (!live.empty()) {
                _viewport_3d->setCanonicalMesh(live, false, ft->fusedKeyframesCount() <= 2);
            }
        }
    }
}

void Zero2CADMainWindow::updateStatusPillsAndPoseReadout(const std::vector<ObjectPose>& poses) {
    const auto& est = _scene_mgr.cadEstimator();
    const int d_pts = est.lastValidDepthPts();
    if (d_pts >= 220) {
        _pill_depth->setStyleSheet("background:#064e3b; color:#a7f3d0; border-radius:5px; padding:6px 10px; font-weight:bold;");
        _pill_depth->setText(QString("🟢 Tín hiệu Depth: Tốt (%1 điểm)").arg(d_pts));
    } else {
        _pill_depth->setStyleSheet("background:#78350f; color:#fde68a; border-radius:5px; padding:6px 10px; font-weight:bold;");
        _pill_depth->setText(QString("🟡 Tín hiệu Depth thưa (%1 điểm)").arg(d_pts));
    }

    _pill_speed->setStyleSheet("background:#1e293b; color:#e2e8f0; border-radius:5px; padding:6px 10px; font-weight:bold;");
    const double lat = std::max(0.1, est.lastTotalLatencyMs());
    _pill_speed->setText(QString("⚡ Độ trễ: %1 ms  (~%2 FPS)").arg(lat, 0, 'f', 1).arg(1000.0 / lat, 0, 'f', 0));

    if (!poses.empty() && poses.front().valid) {
        const auto& p = poses.front();
        _pill_state->setStyleSheet("background:#1e3a8a; color:#bfdbfe; border-radius:5px; padding:6px 10px; font-weight:bold;");
        _pill_state->setText(QString("🟢 Đang bám %1 vật  |  Sai số khớp: %2 mm")
                                 .arg(poses.size())
                                 .arg(p.rmse_m * 1000.0, 0, 'f', 2));

        _lbl_pose_xyz->setText(QString("X: %1 mm\nY: %2 mm\nZ: %3 mm")
                                   .arg(p.t[0] * 1000.0, 7, 'f', 1)
                                   .arg(p.t[1] * 1000.0, 7, 'f', 1)
                                   .arg(p.t[2] * 1000.0, 7, 'f', 1));
        _lbl_pose_rpy->setText(QString("Roll : %1°\nPitch: %2°\nYaw  : %3°")
                                   .arg(p.roll_deg, 6, 'f', 1)
                                   .arg(p.pitch_deg, 6, 'f', 1)
                                   .arg(p.yaw_deg, 6, 'f', 1));
    } else {
        _pill_state->setStyleSheet("background:#3f1d2e; color:#fbcfe8; border-radius:5px; padding:6px 10px; font-weight:bold;");
        _pill_state->setText("🔍 Đang tìm kiếm vật thể trong khung hình...");
    }
}

// ─── Mode 1 Actions: Point / Box Selection & Crystallization ────────────────

void Zero2CADMainWindow::onVideoPointClicked(int u, int v) {
    if (_mode != ModeScanUnknown || !_latest_frame.valid()) return;
    _scene_mgr.clearModelFreeObjects();
    const std::string name = _edit_scan_name->text().trimmed().isEmpty()
                                 ? "vat_moi"
                                 : _edit_scan_name->text().trimmed().toStdString();
    const int id = _scene_mgr.spawnModelFreeFromClick(_latest_frame, cv::Point(u, v), name);
    if (id > 0) {
        _latest_poses = _scene_mgr.processFrame(_latest_frame, false);
        CanonicalMesh m = _scene_mgr.activeModelFreeTracker()->extractLiveMesh(_chk_heatmap->isChecked());
        if (!m.empty()) _viewport_3d->setCanonicalMesh(m, true, true);
        renderCurrentFrameToViews();
        appendLog(QString("🎯 Đã bắt dính vật thể '%1' tại điểm (%2, %3). Bấm Tiếp tục (Space) để xoay quét thêm mặt!").arg(QString::fromStdString(name)).arg(u).arg(v));
    } else {
        _lbl_scan_hint->setText("⚠ Vị trí vừa bấm bị khuyết chiều sâu — hãy bấm vào phần thân rõ hơn của vật!");
    }
}

void Zero2CADMainWindow::onVideoBoxSelected(const QRect& img_rect) {
    if (_mode != ModeScanUnknown || !_latest_frame.valid()) return;
    _scene_mgr.clearModelFreeObjects();
    const std::string name = _edit_scan_name->text().trimmed().isEmpty()
                                 ? "vat_moi"
                                 : _edit_scan_name->text().trimmed().toStdString();
    const cv::Rect box(img_rect.x(), img_rect.y(), img_rect.width(), img_rect.height());
    const int id = _scene_mgr.spawnModelFreeFromBox(_latest_frame, box, name);
    if (id > 0) {
        _latest_poses = _scene_mgr.processFrame(_latest_frame, false);
        CanonicalMesh m = _scene_mgr.activeModelFreeTracker()->extractLiveMesh(_chk_heatmap->isChecked());
        if (!m.empty()) _viewport_3d->setCanonicalMesh(m, true, true);
        renderCurrentFrameToViews();
        appendLog(QString("🎯 Đã khoanh vùng thành công vật thể '%1'!").arg(QString::fromStdString(name)));
    } else {
        _lbl_scan_hint->setText("⚠ Khung vừa kéo không đủ điểm chiều sâu hợp lệ!");
    }
}

void Zero2CADMainWindow::onFinishScanToCadClicked() {
    auto* ft = _scene_mgr.activeModelFreeTracker();
    if (!ft) {
        QMessageBox::information(this, "Chưa quét vật nào",
                                 "Hãy Click hoặc Kéo khung quanh vật trên khung Video bên trái trước nhé!");
        return;
    }
    CanonicalMesh cad = ft->crystallizeToCanonicalMesh();
    if (cad.empty()) {
        QMessageBox::warning(this, "Chưa đủ dữ liệu", "Hãy cho video chạy thêm vài góc nhìn trước khi kết tinh!");
        return;
    }

    const QString name = _edit_scan_name->text().trimmed().isEmpty() ? "vat_moi" : _edit_scan_name->text().trimmed();
    const QString out_dir = resolveProjectRoot() + "/CAD_DATA/" + name;
    QDir().mkpath(out_dir);
    const QString out_ply = out_dir + "/" + name + "_mesh.ply";
    cad.saveBinaryPly(out_ply.toStdString());

    _current_mesh_path = out_ply;
    populateDiscoveredCadFiles();
    _viewport_3d->setCanonicalMesh(cad, true, true);
    switchWorkflowMode(ModeEditAndPack);
    appendLog("💎 Đã chuyển lưới quét sang bước ② Chỉnh Sửa 3D & Tạo Model: " + out_ply);
}

// ─── Mode 2 Actions: Mesh Editing & 1-Click ONNX Builder ────────────────────

void Zero2CADMainWindow::onCadListClicked(QListWidgetItem* item) {
    if (!item) return;
    const QString path = item->data(Qt::UserRole).toString();
    if (QFile::exists(path) && _viewport_3d->loadMeshFile(path)) {
        _current_mesh_path = path;
        QString base = QFileInfo(path).completeBaseName();
        base.remove("_mesh");
        _edit_scan_name->setText(base);
    }
}

void Zero2CADMainWindow::onOpenExternalMeshClicked() {
    const QString path = QFileDialog::getOpenFileName(
        this, "Mở File 3D (.stl / .ply / .obj)", resolveProjectRoot(), "3D Mesh (*.ply *.stl *.obj)");
    if (!path.isEmpty() && _viewport_3d->loadMeshFile(path)) {
        _current_mesh_path = path;
        _edit_scan_name->setText(QFileInfo(path).completeBaseName());
    }
}

void Zero2CADMainWindow::onSavePlyClicked() {
    if (!_viewport_3d->hasMesh()) return;
    const QString path = QFileDialog::getSaveFileName(this, "Lưu File PLY", _current_mesh_path, "PLY (*.ply)");
    if (!path.isEmpty() && _viewport_3d->savePlyFile(path)) {
        _current_mesh_path = path;
        appendLog("💾 Đã lưu: " + path);
    }
}

void Zero2CADMainWindow::onSaveObjClicked() {
    if (!_viewport_3d->hasMesh()) return;
    const QString path = QFileDialog::getSaveFileName(this, "Xuất File OBJ", "cad_export.obj", "OBJ (*.obj)");
    if (!path.isEmpty() && _viewport_3d->saveObjFile(path)) {
        appendLog("📤 Đã xuất OBJ: " + path);
    }
}

void Zero2CADMainWindow::onCleanAndSharpenCadClicked() {
    if (!_viewport_3d->hasMesh()) return;
    if (_current_mesh_path.isEmpty()) {
        _current_mesh_path = resolveProjectRoot() + "/CAD_DATA/temp_edit.ply";
    }
    _viewport_3d->savePlyFile(_current_mesh_path);
    const QFileInfo fi(_current_mesh_path);
    const QString out_path = fi.absolutePath() + "/" + fi.completeBaseName() + "_clean.ply";
    const QString script = resolveProjectRoot() + "/python/cad_postprocess/crystallize_cad.py";

    _btn_sharpen_cad->setEnabled(false);
    _btn_sharpen_cad->setText("⏳ Đang làm mịn & bắt sắc cạnh...");
    auto* proc = new QProcess(this);
    proc->start(resolvePythonBin(), {script, _current_mesh_path, "-o", out_path});
    connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this, proc, out_path](int code, QProcess::ExitStatus) {
                _btn_sharpen_cad->setEnabled(true);
                _btn_sharpen_cad->setText("✨ Tự Làm Phẳng Mặt & Sắc Cạnh Cơ Khí");
                if (code == 0 && QFile::exists(out_path)) {
                    _current_mesh_path = out_path;
                    _viewport_3d->loadMeshFile(out_path);
                    appendLog("✨ Đã làm phẳng mặt & chuẩn hóa tâm thành công!");
                } else {
                    QMessageBox::warning(this, "Lỗi xử lý", QString::fromUtf8(proc->readAllStandardError()));
                }
                proc->deleteLater();
            });
}

void Zero2CADMainWindow::onOneClickBuildOnnxClicked() {
    if (!_viewport_3d->hasMesh()) {
        QMessageBox::information(this, "Chưa có mẫu 3D", "Hãy chọn một file 3D ở danh sách trên trước!");
        return;
    }

    QString model_name = _edit_scan_name->text().trimmed();
    if (model_name.isEmpty()) model_name = "custom_cad_model";
    const QString out_dir = resolveProjectRoot() + "/CAD_DATA/" + model_name;
    QDir().mkpath(out_dir);
    const QString saved_ply = out_dir + "/" + model_name + "_mesh.ply";
    _viewport_3d->savePlyFile(saved_ply);

    // Export C++ 4-tier hierarchy metadata alongside ONNX build
    CADHierarchyBuilder::exportCanonicalBundle(_viewport_3d->exportCanonicalMesh(),
                                              out_dir.toStdString(), model_name.toStdString());

    const QString script = resolveProjectRoot() + "/python/packaging/one_click_cad_to_onnx.py";
    const QString expected_onnx = resolveProjectRoot() + "/models/" + model_name + ".onnx";

    _btn_build_onnx->setEnabled(false);
    _bar_onnx_build->setValue(5);
    _bar_onnx_build->show();

    auto* proc = new QProcess(this);
    proc->setProcessChannelMode(QProcess::MergedChannels);
    connect(proc, &QProcess::readyReadStandardOutput, this, [this, proc] {
        const QString out = QString::fromUtf8(proc->readAllStandardOutput());
        QRegularExpression re("\\[PROGRESS\\s+(\\d+)\\]\\s*(.*)");
        for (const QString& line : out.split('\n', Qt::SkipEmptyParts)) {
            const auto m = re.match(line);
            if (m.hasMatch()) {
                _bar_onnx_build->setValue(m.captured(1).toInt());
                _lbl_footer_status->setText(m.captured(2));
            }
            appendLog(line);
        }
    });

    proc->start(resolvePythonBin(), {script, "--mesh", saved_ply, "--name", model_name});
    connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this, proc, expected_onnx, model_name](int code, QProcess::ExitStatus) {
                _btn_build_onnx->setEnabled(true);
                if (code == 0 && QFile::exists(expected_onnx)) {
                    _bar_onnx_build->setValue(100);
                    populateDiscoveredOnnxModels(expected_onnx);
                    const auto ans = QMessageBox::question(
                        this, "Tạo Model .onnx Thành Công!",
                        QString("Đã đóng gói xong '%1.onnx'!\nBạn có muốn chuyển sang bước ③ Nhận Diện 6DoF để chạy thử ngay không?").arg(model_name),
                        QMessageBox::Yes | QMessageBox::No);
                    if (ans == QMessageBox::Yes) {
                        switchWorkflowMode(ModeRun6DoF);
                    }
                } else {
                    QMessageBox::warning(this, "Đóng gói thất bại", "Mở 'Nhật ký chi tiết' ở góc dưới trái để xem nguyên nhân.");
                }
                proc->deleteLater();
            });
}

// ─── Mode 3 Actions: 1-Click Model Switching ────────────────────────────────

void Zero2CADMainWindow::onOnnxModelListClicked(QListWidgetItem* item) {
    if (!item) return;
    loadOnnxModelByPath(item->data(Qt::UserRole).toString());
}

void Zero2CADMainWindow::onBrowseExternalOnnxClicked() {
    const QString path = QFileDialog::getOpenFileName(
        this, "Chọn File Model (.onnx)", resolveProjectRoot() + "/models", "ONNX (*.onnx)");
    if (!path.isEmpty()) {
        populateDiscoveredOnnxModels(path);
        loadOnnxModelByPath(path);
    }
}

bool Zero2CADMainWindow::loadOnnxModelByPath(const QString& path) {
    if (path.isEmpty() || !QFile::exists(path)) return false;
    if (_scene_mgr.loadCadModelOnnx(path.toStdString(),
                                    _chk_multi_obj->isChecked(),
                                    _chk_smooth_track->isChecked())) {
        appendLog(QString("📦 Đang kích hoạt model: %1 (Đường chéo %2 mm)")
                      .arg(QString::fromStdString(_scene_mgr.cadEstimator().modelName()))
                      .arg(_scene_mgr.cadEstimator().realBoundingDiagM() * 1000.0, 0, 'f', 1));
        renderCurrentFrameToViews();
        return true;
    }
    return false;
}

void Zero2CADMainWindow::appendLog(const QString& msg) {
    const QString ts = QDateTime::currentDateTime().toString("HH:mm:ss");
    _log_console->appendPlainText(QString("[%1] %2").arg(ts, msg));
    _lbl_footer_status->setText(msg);
}

} // namespace z2c
