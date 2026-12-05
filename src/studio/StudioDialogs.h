#pragma once

#include <QComboBox>
#include <QDialog>
#include <QDoubleSpinBox>
#include <QLineEdit>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QSpinBox>
#include <QVBoxLayout>
#include <QWidget>

namespace z2c {

// Clean Progressive-Disclosure Accordion Widget: keeps advanced parameters tucked away until needed!
class CollapsibleDrawer : public QWidget {
    Q_OBJECT
public:
    explicit CollapsibleDrawer(const QString& title, QWidget* parent = nullptr);
    QVBoxLayout* contentLayout() const noexcept { return _body_layout; }
    void setExpanded(bool open);

private:
    QString _base_title;
    QPushButton* _toggle_btn = nullptr;
    QWidget* _body = nullptr;
    QVBoxLayout* _body_layout = nullptr;
};

// Clean Modal Dialog: CAD Canonical Orientation (R/P/Y) & Rotational Symmetry Configuration
class CadOrientationSymmetryDialog : public QDialog {
    Q_OBJECT
public:
    CadOrientationSymmetryDialog(const QString& cad_name,
                                 const QString& current_sym,
                                 QWidget* parent = nullptr);

    QString selectedSymmetry() const;
    double rollDeg() const;
    double pitchDeg() const;
    double yawDeg() const;

private:
    QComboBox* _combo_sym = nullptr;
    QDoubleSpinBox* _spin_roll = nullptr;
    QDoubleSpinBox* _spin_pitch = nullptr;
    QDoubleSpinBox* _spin_yaw = nullptr;
};

// Clean Modal Dialog: Static RGB + 16-bit Depth Image Pair Picker (auto-finds companion depth & intrinsics)
class StaticRgbdPickerDialog : public QDialog {
    Q_OBJECT
public:
    explicit StaticRgbdPickerDialog(const QString& default_dir, QWidget* parent = nullptr);
    QString rgbPath() const;
    QString depthPath() const;

private:
    QString _default_dir;
    QLineEdit* _edit_rgb = nullptr;
    QLineEdit* _edit_depth = nullptr;
};

// Clean Modal Dialog: Embedded RKNN Export & NPU Simulator for Orange Pi 5B (RK3588S)
class RknnExportSimDialog : public QDialog {
    Q_OBJECT
public:
    RknnExportSimDialog(const QString& project_root,
                        const QString& python_bin,
                        const QString& initial_cad_name,
                        QWidget* parent = nullptr);

private:
    QString _root;
    QString _py;
    QComboBox* _combo_cad = nullptr;
    QComboBox* _combo_soc = nullptr;
    QComboBox* _combo_dtype = nullptr;
    QSpinBox* _spin_samples = nullptr;
    QProgressBar* _bar = nullptr;
    QPlainTextEdit* _log = nullptr;
    QPushButton* _btn_export = nullptr;
    QPushButton* _btn_sim = nullptr;
};

} // namespace z2c
