#include "StudioDialogs.h"

#include <QDesktopServices>
#include <QDialogButtonBox>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QProcess>
#include <QSet>
#include <QUrl>

namespace z2c {

// ─── CollapsibleDrawer ──────────────────────────────────────────────────────

CollapsibleDrawer::CollapsibleDrawer(const QString& title, QWidget* parent)
    : QWidget(parent), _base_title(title) {
    auto* vl = new QVBoxLayout(this);
    vl->setContentsMargins(0, 2, 0, 2);
    vl->setSpacing(4);

    _toggle_btn = new QPushButton("▸ " + _base_title, this);
    _toggle_btn->setCheckable(true);
    _toggle_btn->setStyleSheet(
        "QPushButton { background:transparent; color:#94a3b8; border:none; text-align:left; padding:3px 2px; font-size:11px; font-weight:600; }"
        "QPushButton:hover { color:#38bdf8; }");

    _body = new QWidget(this);
    _body->setStyleSheet("QWidget { background:#0b1120; border:1px solid #1e293b; border-radius:6px; }");
    _body_layout = new QVBoxLayout(_body);
    _body_layout->setContentsMargins(8, 8, 8, 8);
    _body_layout->setSpacing(6);
    _body->hide();

    vl->addWidget(_toggle_btn);
    vl->addWidget(_body);

    connect(_toggle_btn, &QPushButton::toggled, this, &CollapsibleDrawer::setExpanded);
}

void CollapsibleDrawer::setExpanded(bool open) {
    _toggle_btn->blockSignals(true);
    _toggle_btn->setChecked(open);
    _toggle_btn->setText((open ? "▾ " : "▸ ") + _base_title);
    _toggle_btn->blockSignals(false);
    _body->setVisible(open);
}

// ─── CadOrientationSymmetryDialog ───────────────────────────────────────────

CadOrientationSymmetryDialog::CadOrientationSymmetryDialog(const QString& cad_name,
                                                           const QString& current_sym,
                                                           QWidget* parent)
    : QDialog(parent) {
    setWindowTitle("Cấu Hình Hướng Gốc & Đối Xứng CAD — " + cad_name);
    resize(440, 280);

    auto* vl = new QVBoxLayout(this);
    auto* desc = new QLabel(
        "Chỉnh góc xoay gốc tọa độ CAD (khớp trục gắp Robot) và khai báo nhóm đối xứng hình học "
        "để huấn luyện InfoNCE & tính chuẩn ADD-S.", this);
    desc->setWordWrap(true);
    desc->setStyleSheet("color:#94a3b8; font-size:11px;");
    vl->addWidget(desc);

    auto* form = new QFormLayout;
    _combo_sym = new QComboBox(this);
    _combo_sym->addItem("Không đối xứng (Asymmetric — G={I})", "None");
    _combo_sym->addItem("Đối xứng C2 quanh trục Z (Xoay 180°)", "Discrete_C2_Z");
    _combo_sym->addItem("Đối xứng C4 quanh trục Z (Xoay 90°/180°/270°)", "Discrete_C4_Z");
    _combo_sym->addItem("Đối xứng D2 (Hộp chữ nhật X/Y/Z 180°)", "Discrete_D2");
    _combo_sym->addItem("Đối xứng Tròn xoay quanh trục Z (Continuous Z)", "Continuous_Z");

    for (int i = 0; i < _combo_sym->count(); ++i) {
        if (_combo_sym->itemData(i).toString() == current_sym) {
            _combo_sym->setCurrentIndex(i);
            break;
        }
    }

    auto makeAngleSpin = [this]() {
        auto* s = new QDoubleSpinBox(this);
        s->setRange(-180.0, 180.0);
        s->setSingleStep(90.0);
        s->setDecimals(1);
        s->setSuffix("°");
        return s;
    };
    _spin_roll  = makeAngleSpin();
    _spin_pitch = makeAngleSpin();
    _spin_yaw   = makeAngleSpin();

    auto* rot_hl = new QHBoxLayout;
    rot_hl->addWidget(new QLabel("R:")); rot_hl->addWidget(_spin_roll);
    rot_hl->addWidget(new QLabel("P:")); rot_hl->addWidget(_spin_pitch);
    rot_hl->addWidget(new QLabel("Y:")); rot_hl->addWidget(_spin_yaw);

    form->addRow("Nhóm đối xứng:", _combo_sym);
    form->addRow("Xoay gốc CAD:", rot_hl);
    vl->addLayout(form);
    vl->addStretch(1);

    auto* box = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    connect(box, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(box, &QDialogButtonBox::rejected, this, &QDialog::reject);
    vl->addWidget(box);
}

QString CadOrientationSymmetryDialog::selectedSymmetry() const { return _combo_sym->currentData().toString(); }
double CadOrientationSymmetryDialog::rollDeg() const  { return _spin_roll->value(); }
double CadOrientationSymmetryDialog::pitchDeg() const { return _spin_pitch->value(); }
double CadOrientationSymmetryDialog::yawDeg() const   { return _spin_yaw->value(); }

// ─── StaticRgbdPickerDialog ─────────────────────────────────────────────────

StaticRgbdPickerDialog::StaticRgbdPickerDialog(const QString& default_dir, QWidget* parent)
    : QDialog(parent), _default_dir(default_dir) {
    setWindowTitle("Mở Cặp Ảnh Tĩnh RGB + Depth 16-bit");
    resize(520, 210);

    auto* vl = new QVBoxLayout(this);
    auto* hint = new QLabel(
        "Chọn ảnh màu RGB (.png/.jpg) và ảnh chiều sâu 16-bit (.png). "
        "Hệ thống tự động đọc intrinsics.json hoặc dump_meta.txt đi kèm nếu có.", this);
    hint->setWordWrap(true);
    hint->setStyleSheet("color:#94a3b8; font-size:11px;");
    vl->addWidget(hint);

    auto* form = new QFormLayout;
    _edit_rgb = new QLineEdit(this);
    _edit_depth = new QLineEdit(this);
    auto* btn_rgb = new QPushButton("📂 Chọn RGB", this);
    auto* btn_dep = new QPushButton("📂 Chọn Depth", this);

    auto* r_hl = new QHBoxLayout; r_hl->addWidget(_edit_rgb, 1); r_hl->addWidget(btn_rgb);
    auto* d_hl = new QHBoxLayout; d_hl->addWidget(_edit_depth, 1); d_hl->addWidget(btn_dep);
    form->addRow("Ảnh màu RGB:", r_hl);
    form->addRow("Ảnh Depth 16-bit:", d_hl);
    vl->addLayout(form);

    connect(btn_rgb, &QPushButton::clicked, this, [this] {
        const QString p = QFileDialog::getOpenFileName(this, "Chọn ảnh RGB", _default_dir, "Images (*.png *.jpg *.jpeg)");
        if (p.isEmpty()) return;
        _edit_rgb->setText(p);
        // Auto-guess companion depth image!
        const QFileInfo fi(p);
        const QString dir = fi.absolutePath();
        const QString stem = fi.completeBaseName();
        const QStringList cands = {
            dir + "/depth.png",
            dir + "/" + QString(stem).replace("color", "depth") + ".png",
            dir + "/../depth_raw/" + stem + ".png",
            dir + "/../depth/" + stem + ".png"
        };
        for (const QString& c : cands) {
            if (QFileInfo::exists(c)) {
                _edit_depth->setText(QFileInfo(c).canonicalFilePath());
                break;
            }
        }
    });
    connect(btn_dep, &QPushButton::clicked, this, [this] {
        const QString p = QFileDialog::getOpenFileName(this, "Chọn ảnh Depth 16-bit", _default_dir, "Depth PNG (*.png)");
        if (!p.isEmpty()) _edit_depth->setText(p);
    });

    auto* box = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    connect(box, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(box, &QDialogButtonBox::rejected, this, &QDialog::reject);
    vl->addWidget(box);
}

QString StaticRgbdPickerDialog::rgbPath() const   { return _edit_rgb->text().trimmed(); }
QString StaticRgbdPickerDialog::depthPath() const { return _edit_depth->text().trimmed(); }

// ─── RknnExportSimDialog ────────────────────────────────────────────────────

RknnExportSimDialog::RknnExportSimDialog(const QString& project_root,
                                         const QString& python_bin,
                                         const QString& initial_cad_name,
                                         QWidget* parent)
    : QDialog(parent), _root(project_root), _py(python_bin) {
    setWindowTitle("Triển Khai Nhúng NPU — Orange Pi 5B (Rockchip RK3588)");
    resize(620, 470);

    auto* vl = new QVBoxLayout(this);
    auto* form = new QFormLayout;

    _combo_cad = new QComboBox(this);
    QSet<QString> seen_cads;
    for (const QString& dir_path : {_root + "/output/cad2pose/onnx_models", _root + "/models"}) {
        QDir mdir(dir_path);
        for (const QFileInfo& fi : mdir.entryInfoList(QStringList{"*.onnx"}, QDir::Files, QDir::Name)) {
            const QString fn = fi.fileName();
            if (fn.contains("backbone") || fn.contains("npu") || fn.contains("dinov2") || fn.contains("fastsam")) continue;
            const QString stem = fi.completeBaseName();
            if (seen_cads.contains(stem)) continue;
            seen_cads.insert(stem);
            _combo_cad->addItem(stem);
        }
    }
    if (!initial_cad_name.isEmpty()) {
        const int idx = _combo_cad->findText(initial_cad_name);
        if (idx >= 0) _combo_cad->setCurrentIndex(idx);
        else _combo_cad->addItem(initial_cad_name);
    }

    _combo_soc = new QComboBox(this);
    _combo_soc->addItem("rk3588 (Orange Pi 5B / 5 Plus — 6 TOPS NPU)", "rk3588");
    _combo_soc->addItem("rk3568 (1 TOPS NPU)", "rk3568");
    _combo_soc->addItem("rk3566 (1 TOPS NPU)", "rk3566");

    _combo_dtype = new QComboBox(this);
    _combo_dtype->addItem("FP16 (Khuyến nghị — Độ chính xác 100%)", "fp16");
    _combo_dtype->addItem("INT8 (Lượng tử hóa tối ưu RAM)", "int8");

    _spin_samples = new QSpinBox(this);
    _spin_samples->setRange(5, 200);
    _spin_samples->setValue(20);

    form->addRow("Mô hình CAD:", _combo_cad);
    form->addRow("Vi xử lý đích:", _combo_soc);
    form->addRow("Độ chính xác:", _combo_dtype);
    form->addRow("Số mẫu giả lập:", _spin_samples);
    vl->addLayout(form);

    _bar = new QProgressBar(this);
    _bar->setRange(0, 0);
    _bar->hide();
    vl->addWidget(_bar);

    _log = new QPlainTextEdit(this);
    _log->setReadOnly(true);
    _log->setStyleSheet("QPlainTextEdit { background:#090d16; color:#7dd3fc; font-family:monospace; font-size:11px; }");
    vl->addWidget(_log, 1);

    auto* btn_hl = new QHBoxLayout;
    _btn_export = new QPushButton("🚀 Biên Dịch .rknn", this);
    _btn_sim    = new QPushButton("🧪 Chạy Giả Lập Độ Chính Xác NPU", this);
    auto* btn_open = new QPushButton("📁 Thư Mục Xuất", this);
    auto* btn_close = new QPushButton("Đóng", this);
    btn_hl->addWidget(_btn_export);
    btn_hl->addWidget(_btn_sim);
    btn_hl->addWidget(btn_open);
    btn_hl->addStretch(1);
    btn_hl->addWidget(btn_close);
    vl->addLayout(btn_hl);

    auto runScript = [this](const QStringList& args) {
        _btn_export->setEnabled(false);
        _btn_sim->setEnabled(false);
        _bar->show();
        auto* proc = new QProcess(this);
        proc->setProcessChannelMode(QProcess::MergedChannels);
        connect(proc, &QProcess::readyReadStandardOutput, this, [this, proc] {
            _log->appendPlainText(QString::fromUtf8(proc->readAllStandardOutput()).trimmed());
        });
        connect(proc, &QProcess::errorOccurred, this, [this, proc](QProcess::ProcessError err) {
            _log->appendPlainText("⚠ Lỗi chạy Python (" + QString::number(static_cast<int>(err)) + "): " + proc->errorString());
            if (err == QProcess::FailedToStart) {
                _bar->hide();
                _btn_export->setEnabled(true);
                _btn_sim->setEnabled(true);
                proc->deleteLater();
            }
        });
        connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this, [this, proc](int, QProcess::ExitStatus) {
            _bar->hide();
            _btn_export->setEnabled(true);
            _btn_sim->setEnabled(true);
            proc->deleteLater();
        });
        proc->start(_py, args);
    };

    connect(_btn_export, &QPushButton::clicked, this, [this, runScript] {
        _log->clear();
        runScript({_root + "/python/packaging/convert_to_rknn.py",
                   "--cad-name", _combo_cad->currentText(),
                   "--target", _combo_soc->currentData().toString(),
                   "--dtype", _combo_dtype->currentData().toString()});
    });
    connect(_btn_sim, &QPushButton::clicked, this, [this, runScript] {
        _log->clear();
        runScript({_root + "/python/packaging/simulate_rknn_embedded.py",
                   "--cad-name", _combo_cad->currentText(),
                   "--num-samples", QString::number(_spin_samples->value())});
    });
    connect(btn_open, &QPushButton::clicked, this, [this] {
        const QString cad_name = _combo_cad->currentText();
        const QString z2c_dir = _root + "/output/cad2pose/rknn_embedded/" + cad_name;
        const QString leg_dir = _root + "/deploy_orange_pi_5b/" + cad_name;
        const QString d = QDir(z2c_dir).exists() ? z2c_dir : (QDir(leg_dir).exists() ? leg_dir : z2c_dir);
        QDir().mkpath(d);
        QDesktopServices::openUrl(QUrl::fromLocalFile(d));
    });
    connect(btn_close, &QPushButton::clicked, this, &QDialog::accept);
}

} // namespace z2c
