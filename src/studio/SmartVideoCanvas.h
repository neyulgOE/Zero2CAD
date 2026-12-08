#pragma once

#include "z2c/engine/SceneGraphManager.h"
#include "z2c/hal/RgbdFrame.h"

#include <QImage>
#include <QMouseEvent>
#include <QPointF>
#include <QRectF>
#include <QRubberBand>
#include <QWidget>
#include <vector>

namespace z2c {

struct OverlayStyleFlags {
    bool show_obb_box = true;
    bool show_cad_wireframe = true;
    bool show_axes_and_hud = true;
    bool show_segmented_cloud = false;
    bool show_ground_truth = true;
};

// High-DPI Anti-Aliased QPainter Video & 6DoF HUD Canvas:
// Eliminates OpenCV jagged lines/contours, culls hidden back-facing CAD edges,
// supports 2D ROI Crop (left-drag, right-click/double-click reset) AND Point/Box Object Selection.
class SmartVideoCanvas : public QWidget {
    Q_OBJECT
public:
    enum class InteractionMode {
        None = 0,
        RoiCrop2D = 1,    // Left-drag crops 2D ROI, Right-click/DblClick clears ROI
        SelectObject = 2  // Click point or Drag box to spawn Model-Free Point2Pose tracker
    };

    explicit SmartVideoCanvas(QWidget* parent = nullptr);

    void setInteractionMode(InteractionMode mode);
    InteractionMode interactionMode() const noexcept { return _interaction_mode; }

    void setOverlayFlags(const OverlayStyleFlags& flags);
    OverlayStyleFlags overlayFlags() const noexcept { return _flags; }

    void setSourceBadge(const QString& text, const QColor& accent);

    // Update displayed RGB frame + thread-safe 6DoF snapshot (zero lock contention / zero data race!)
    void updateSceneView(const RgbdFrame& frame,
                         uint64_t frame_seq,
                         const std::vector<ObjectPose>& poses,
                         const SceneRenderSnapshot& snap,
                         bool paused = false,
                         bool has_gt = false,
                         const cv::Matx33d& gt_R = cv::Matx33d::eye(),
                         const cv::Vec3d& gt_t = cv::Vec3d(0, 0, 0),
                         double latency_ms = 0.0);

    void clearScene();

    // 2D ROI Crop API (normalized 0..1)
    bool hasActiveRoi() const noexcept;
    cv::Rect currentRoiImageSpace(int img_w, int img_h) const;
    void clearRoi();

signals:
    void pointClicked(int u, int v);
    void boxSelected(const QRect& img_rect);
    void roiChanged(bool active);

protected:
    void paintEvent(QPaintEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;

private:
    QRectF targetImageRect() const;
    bool widgetToImageNorm(const QPointF& wp, QPointF& out_norm) const;

    InteractionMode _interaction_mode = InteractionMode::RoiCrop2D;
    OverlayStyleFlags _flags;

    cv::Mat _rgb_buffer;
    QImage _rendered_img;
    uint64_t _last_frame_seq = 0;
    CameraIntrinsics _intr;
    std::vector<ObjectPose> _poses;
    SceneRenderSnapshot _snap;
    bool _paused = false;
    bool _has_gt = false;
    cv::Matx33d _gt_R = cv::Matx33d::eye();
    cv::Vec3d _gt_t{0, 0, 0};
    double _latency_ms = 0.0;
    int _frame_w = 640;
    int _frame_h = 480;
    bool _has_frame = false;

    QString _source_badge = "CHỜ NGUỒN PHÁT";
    QColor _badge_color{148, 163, 184};

    // Normalized ROI / Selection drag state
    bool _dragging = false;
    QPointF _drag_start_norm;
    QPointF _drag_cur_norm;
    bool _has_roi = false;
    QRectF _roi_norm;
};

} // namespace z2c
