#include "SmartVideoCanvas.h"

#include <QPainter>
#include <QPainterPath>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace z2c {

namespace {
void drawChamferedBanner(QPainter& p, const QRectF& r, qreal cut, const QColor& bg, const QColor& border) {
    QPolygonF poly;
    poly << QPointF(r.left() + cut, r.top())
         << QPointF(r.right(), r.top())
         << QPointF(r.right(), r.bottom() - cut)
         << QPointF(r.right() - cut, r.bottom())
         << QPointF(r.left(), r.bottom())
         << QPointF(r.left(), r.top() + cut);
    p.setBrush(bg);
    p.setPen(QPen(border, 1.1));
    p.drawPolygon(poly);
}
} // namespace

SmartVideoCanvas::SmartVideoCanvas(QWidget* parent) : QWidget(parent) {
    setMinimumSize(380, 280);
    setMouseTracking(true);
    setAutoFillBackground(false);
}

void SmartVideoCanvas::setInteractionMode(InteractionMode mode) {
    _interaction_mode = mode;
    _dragging = false;
    setCursor(mode == InteractionMode::None ? Qt::ArrowCursor : Qt::CrossCursor);
    update();
}

void SmartVideoCanvas::setOverlayFlags(const OverlayStyleFlags& flags) {
    _flags = flags;
    update();
}

void SmartVideoCanvas::setSourceBadge(const QString& text, const QColor& accent) {
    _source_badge = text;
    _badge_color = accent;
    update();
}

void SmartVideoCanvas::clearScene() {
    _has_frame = false;
    _last_frame_seq = 0;
    _rendered_img = QImage();
    _poses.clear();
    update();
}

bool SmartVideoCanvas::hasActiveRoi() const noexcept {
    return _has_roi && _roi_norm.width() > 0.03 && _roi_norm.height() > 0.03;
}

cv::Rect SmartVideoCanvas::currentRoiImageSpace(int img_w, int img_h) const {
    if (!hasActiveRoi() || img_w <= 0 || img_h <= 0) return cv::Rect();
    const int rx = std::clamp(static_cast<int>(std::round(_roi_norm.x() * img_w)), 0, std::max(0, img_w - 1));
    const int ry = std::clamp(static_cast<int>(std::round(_roi_norm.y() * img_h)), 0, std::max(0, img_h - 1));
    const int rw = std::clamp(static_cast<int>(std::round(_roi_norm.width() * img_w)), 1, img_w - rx);
    const int rh = std::clamp(static_cast<int>(std::round(_roi_norm.height() * img_h)), 1, img_h - ry);
    return cv::Rect(rx, ry, rw, rh);
}

void SmartVideoCanvas::clearRoi() {
    const bool had = hasActiveRoi();
    _has_roi = false;
    _dragging = false;
    _roi_norm = QRectF();
    update();
    if (had) emit roiChanged(false);
}

void SmartVideoCanvas::updateSceneView(const RgbdFrame& frame,
                                       uint64_t frame_seq,
                                       const std::vector<ObjectPose>& poses,
                                       const SceneRenderSnapshot& snap,
                                       bool paused,
                                       bool has_gt,
                                       const cv::Matx33d& gt_R,
                                       const cv::Vec3d& gt_t,
                                       double latency_ms) {
    if (!frame.valid() || frame.rgb.empty()) return;

    const bool need_fg_blend = (_interaction_mode == InteractionMode::SelectObject) &&
                               !snap.combined_fg_mask.empty() &&
                               snap.combined_fg_mask.size() == frame.rgb.size();

    // Only convert RGB buffer when camera frame changed or foreground highlight mask is active!
    if (!_has_frame || frame_seq != _last_frame_seq || need_fg_blend) {
        cv::cvtColor(frame.rgb, _rgb_buffer, cv::COLOR_BGR2RGB);
        if (need_fg_blend) {
            for (int y = 0; y < _rgb_buffer.rows; ++y) {
                const auto* mr = snap.combined_fg_mask.ptr<uint8_t>(y);
                auto* vr = _rgb_buffer.ptr<cv::Vec3b>(y);
                for (int x = 0; x < _rgb_buffer.cols; ++x) {
                    if (mr[x] > 0) {
                        vr[x][0] = static_cast<uint8_t>((vr[x][0] * 174 + 45 * 82) >> 8);
                        vr[x][1] = static_cast<uint8_t>((vr[x][1] * 174 + 245 * 82) >> 8);
                        vr[x][2] = static_cast<uint8_t>((vr[x][2] * 174 + 150 * 82) >> 8);
                    }
                }
            }
        }
        _frame_w = _rgb_buffer.cols;
        _frame_h = _rgb_buffer.rows;
        // Zero-copy QImage view backed by persistent _rgb_buffer!
        _rendered_img = QImage(_rgb_buffer.data, _rgb_buffer.cols, _rgb_buffer.rows,
                               static_cast<int>(_rgb_buffer.step), QImage::Format_RGB888);
        _last_frame_seq = frame_seq;
        _has_frame = true;
    }

    _intr = frame.intrinsics;
    _poses = poses;
    _snap = snap;
    _paused = paused;
    _has_gt = has_gt;
    _gt_R = gt_R;
    _gt_t = gt_t;
    _latency_ms = latency_ms;
    update();
}

QRectF SmartVideoCanvas::targetImageRect() const {
    if (!_has_frame || _rendered_img.isNull() || width() <= 0 || height() <= 0) {
        return rect();
    }
    const double sx = static_cast<double>(width()) / _rendered_img.width();
    const double sy = static_cast<double>(height()) / _rendered_img.height();
    const double sc = std::min(sx, sy);
    const double dw = _rendered_img.width() * sc;
    const double dh = _rendered_img.height() * sc;
    return QRectF((width() - dw) * 0.5, (height() - dh) * 0.5, dw, dh);
}

bool SmartVideoCanvas::widgetToImageNorm(const QPointF& wp, QPointF& out_norm) const {
    const QRectF ir = targetImageRect();
    if (ir.width() < 8.0 || ir.height() < 8.0) return false;
    out_norm = QPointF(std::clamp((wp.x() - ir.left()) / ir.width(), 0.0, 1.0),
                       std::clamp((wp.y() - ir.top()) / ir.height(), 0.0, 1.0));
    return ir.contains(wp);
}

void SmartVideoCanvas::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), QColor(8, 11, 18));

    if (!_has_frame || _rendered_img.isNull()) {
        p.setRenderHint(QPainter::Antialiasing, true);
        p.setPen(QColor(100, 116, 139));
        p.setFont(QFont("Inter", 11));
        p.drawText(rect().adjusted(24, 24, -24, -24), Qt::AlignCenter | Qt::TextWordWrap,
                   "Chưa mở nguồn hình ảnh\n\n"
                   "👉 Chọn Camera RealSense / Camera Ảo 3D MuJoCo / File .bag ở thanh trên cùng\n"
                   "hoặc bấm [⚡ Demo Mẫu] để trải nghiệm ngay!");
        p.setPen(QPen(QColor(30, 41, 59), 1.0));
        p.drawRoundedRect(rect().adjusted(1, 1, -1, -1), 8, 8);
        return;
    }

    const QRectF ir = targetImageRect();
    // Fast blit during 60 FPS streaming; smooth bicubic filter when paused for inspection
    p.setRenderHint(QPainter::SmoothPixmapTransform, _paused);
    p.drawImage(ir, _rendered_img);

    // Paint crisp High-DPI vector overlays directly in widget coordinates (zero intermediate QImage copy!)
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setRenderHint(QPainter::TextAntialiasing, true);
    p.save();
    p.setClipRect(ir);

    const double scale_x = ir.width() / std::max(1, _frame_w);
    const double scale_y = ir.height() / std::max(1, _frame_h);
    const double fx = (_intr.fx > 100.0) ? _intr.fx : 0.95 * _frame_w;
    const double fy = (_intr.fy > 100.0) ? _intr.fy : fx;
    const double cx = (_intr.cx > 10.0) ? _intr.cx : ((_intr.ppx > 10.0) ? _intr.ppx : 0.5 * _frame_w);
    const double cy = (_intr.cy > 10.0) ? _intr.cy : ((_intr.ppy > 10.0) ? _intr.ppy : 0.5 * _frame_h);
    const qreal s = std::clamp(ir.width() / 820.0, 0.65, 1.45);

    auto imgToWidget = [&](double u, double v) -> QPointF {
        return QPointF(ir.left() + u * scale_x, ir.top() + v * scale_y);
    };
    auto projPt = [&](const cv::Matx33d& R, const cv::Vec3d& t, double x, double y, double z) -> QPointF {
        const cv::Vec3d pc = R * cv::Vec3d(x, y, z) + t;
        const double pz = std::max(0.05, pc[2]);
        return imgToWidget(fx * pc[0] / pz + cx, fy * pc[1] / pz + cy);
    };

    const cv::Vec3d cad_min = _snap.cad_min;
    const cv::Vec3d cad_max = _snap.cad_max;
    const auto& edges3d = _snap.cad_edges;

    if (_has_gt && _flags.show_ground_truth && _snap.cad_initialized) {
        const double x0 = cad_min[0], x1 = cad_max[0];
        const double y0 = cad_min[1], y1 = cad_max[1];
        const double z0 = cad_min[2], z1 = cad_max[2];
        const QPointF gc[8] = {
            projPt(_gt_R, _gt_t, x0, y0, z0), projPt(_gt_R, _gt_t, x1, y0, z0),
            projPt(_gt_R, _gt_t, x1, y1, z0), projPt(_gt_R, _gt_t, x0, y1, z0),
            projPt(_gt_R, _gt_t, x0, y0, z1), projPt(_gt_R, _gt_t, x1, y0, z1),
            projPt(_gt_R, _gt_t, x1, y1, z1), projPt(_gt_R, _gt_t, x0, y1, z1)
        };
        p.setPen(QPen(QColor(16, 185, 129, 175), std::max(1.0, 1.4 * s), Qt::DashLine));
        for (int i = 0; i < 4; ++i) {
            p.drawLine(gc[i], gc[(i + 1) % 4]);
            p.drawLine(gc[i + 4], gc[(i + 1) % 4 + 4]);
            p.drawLine(gc[i], gc[i + 4]);
        }
    }

    const QColor palette[4] = {
        QColor(0, 230, 118),
        QColor(255, 159, 28),
        QColor(232, 121, 249),
        QColor(56, 189, 248)
    };

    for (size_t idx = 0; idx < _poses.size(); ++idx) {
        const ObjectPose& pose = _poses[idx];
        if (!pose.valid) continue;

        const QColor inst_col = pose.is_model_free ? QColor(52, 211, 153) : palette[idx % 4];
        const QColor top_col(250, 204, 21);
        const QColor side_col(34, 211, 238);

        cv::Vec3d bmin = cad_min, bmax = cad_max;
        if (pose.is_model_free) {
            bmin = cv::Vec3d(-0.055, -0.055, -0.055);
            bmax = cv::Vec3d( 0.055,  0.055,  0.055);
            for (const auto& fe : _snap.free_entities) {
                if (fe.instance_id == pose.instance_id) {
                    bmin = fe.bbox_min;
                    bmax = fe.bbox_max;
                    break;
                }
            }
        }

        if (_flags.show_segmented_cloud && !pose.segmented_points.empty()) {
            p.setPen(Qt::NoPen);
            p.setBrush(QColor(0, 255, 210, 130));
            const size_t step = std::max<size_t>(1, pose.segmented_points.size() / 400);
            const qreal r_pt = std::max(1.2, 1.5 * s);
            for (size_t i = 0; i < pose.segmented_points.size(); i += step) {
                const auto& sp = pose.segmented_points[i];
                if (sp[2] <= 0.05f) continue;
                p.drawEllipse(imgToWidget(fx * sp[0] / sp[2] + cx, fy * sp[1] / sp[2] + cy), r_pt, r_pt);
            }
        }

        if (_flags.show_cad_wireframe && !pose.is_model_free && !edges3d.empty()) {
            const QColor wf_col = (_poses.size() == 1) ? QColor(0, 229, 255, 225) : inst_col.lighter(120);
            p.setPen(QPen(wf_col, std::max(1.0, 1.3 * s)));
            const size_t max_e = 480;
            const size_t e_step = std::max<size_t>(1, edges3d.size() / max_e);
            for (size_t ei = 0; ei < edges3d.size(); ei += e_step) {
                const auto& e = edges3d[ei];
                const cv::Vec3d pm = pose.R * (0.5 * (cv::Vec3d(e.p0) + cv::Vec3d(e.p1))) + pose.t;
                if (pm[2] <= 0.08) continue;
                const double pm_len = std::max(1e-6, cv::norm(pm));
                const cv::Vec3d n0_c = pose.R * cv::Vec3d(e.n0);
                const cv::Vec3d n1_c = pose.R * cv::Vec3d(e.n1);
                if (n0_c.dot(pm) > 0.10 * pm_len && n1_c.dot(pm) > 0.10 * pm_len) continue;
                p.drawLine(projPt(pose.R, pose.t, e.p0[0], e.p0[1], e.p0[2]),
                           projPt(pose.R, pose.t, e.p1[0], e.p1[1], e.p1[2]));
            }
        }

        const double x0 = bmin[0], x1 = bmax[0];
        const double y0 = bmin[1], y1 = bmax[1];
        const double z0 = bmin[2], z1 = bmax[2];
        const QPointF c[8] = {
            projPt(pose.R, pose.t, x0, y0, z0), projPt(pose.R, pose.t, x1, y0, z0),
            projPt(pose.R, pose.t, x1, y1, z0), projPt(pose.R, pose.t, x0, y1, z0),
            projPt(pose.R, pose.t, x0, y0, z1), projPt(pose.R, pose.t, x1, y0, z1),
            projPt(pose.R, pose.t, x1, y1, z1), projPt(pose.R, pose.t, x0, y1, z1)
        };

        if (_flags.show_obb_box) {
            const Qt::PenStyle st = (pose.method.find("OCCLUDED") != std::string::npos ||
                                     pose.method.find("HOLD") != std::string::npos) ? Qt::DashLine : Qt::SolidLine;
            p.setBrush(Qt::NoBrush);
            p.setPen(QPen(inst_col, std::max(1.3, 1.9 * s), st));
            for (int i = 0; i < 4; ++i) p.drawLine(c[i], c[(i + 1) % 4]);
            p.setPen(QPen(top_col, std::max(1.5, 2.2 * s), st));
            for (int i = 0; i < 4; ++i) p.drawLine(c[i + 4], c[(i + 1) % 4 + 4]);
            p.setPen(QPen(side_col, std::max(1.2, 1.7 * s), st));
            for (int i = 0; i < 4; ++i) p.drawLine(c[i], c[i + 4]);
        }

        if (_flags.show_axes_and_hud) {
            const cv::Vec3d org = (!pose.is_model_free && _snap.cad_is_floor_standing)
                                      ? cv::Vec3d(0, 0, 0)
                                      : (0.5 * (bmin + bmax));
            const double diag = cv::norm(bmax - bmin);
            const double alen = std::clamp(diag * 0.22, 0.03, 0.14);
            const QPointF pc = projPt(pose.R, pose.t, org[0], org[1], org[2]);
            const QPointF px = projPt(pose.R, pose.t, org[0] + alen, org[1], org[2]);
            const QPointF py = projPt(pose.R, pose.t, org[0], org[1] + alen, org[2]);
            const QPointF pz = projPt(pose.R, pose.t, org[0], org[1], org[2] + alen);

            p.setPen(QPen(QColor(255, 65, 65), std::max(1.6, 2.2 * s))); p.drawLine(pc, px);
            p.setPen(QPen(QColor(55, 235, 95), std::max(1.6, 2.2 * s))); p.drawLine(pc, py);
            p.setPen(QPen(QColor(56, 165, 255), std::max(1.6, 2.2 * s))); p.drawLine(pc, pz);

            p.setPen(QPen(QColor(15, 23, 42), 1.0));
            p.setBrush(inst_col);
            p.drawEllipse(pc, std::max(3.5, 4.8 * s), std::max(3.5, 4.8 * s));

            qreal min_x = c[0].x(), min_y = c[0].y();
            for (int k = 1; k < 8; ++k) {
                min_x = std::min(min_x, c[k].x());
                min_y = std::min(min_y, c[k].y());
            }
            const QString tag_txt = pose.is_model_free
                ? QString("⚡ %1 • Z:%2m").arg(QString::fromStdString(pose.model_name)).arg(pose.t[2], 0, 'f', 2)
                : QString("🎯 %1 • %2% | %3mm")
                      .arg(QString::fromStdString(pose.model_name))
                      .arg(qBound(0, static_cast<int>(pose.confidence * 100.0f), 100))
                      .arg(pose.rmse_m * 1000.0, 0, 'f', 1);

            const qreal tw = std::clamp(225.0 * s, 155.0, ir.width() * 0.55);
            const qreal th = 21.0 * s;
            const qreal tx = std::clamp(min_x, ir.left() + 8.0, std::max(ir.left() + 8.0, ir.right() - tw - 8.0));
            const qreal ty = std::clamp(min_y - th - 5.0, ir.top() + 40.0 * s, std::max(ir.top() + 40.0 * s, ir.bottom() - th - 36.0 * s));
            QRectF tag_rect(tx, ty, tw, th);
            drawChamferedBanner(p, tag_rect, 4.0 * s, QColor(15, 23, 42, 220), inst_col);
            p.setPen(QColor(241, 245, 249));
            p.setFont(QFont("JetBrains Mono", std::max(7, static_cast<int>(8.5 * s)), QFont::Bold));
            p.drawText(tag_rect.adjusted(6, 0, -6, 0), Qt::AlignVCenter | Qt::AlignLeft, tag_txt);
        }
    }

    if (_flags.show_axes_and_hud) {
        const QRectF src_pill(ir.left() + 10.0 * s, ir.top() + 10.0 * s, std::min(275.0 * s, ir.width() * 0.50), 24.0 * s);
        drawChamferedBanner(p, src_pill, 4.0 * s, QColor(15, 23, 42, 215), _badge_color);
        p.setPen(_badge_color);
        p.setFont(QFont("Inter", std::max(8, static_cast<int>(8.5 * s)), QFont::Bold));
        p.drawText(src_pill.adjusted(8, 0, -8, 0), Qt::AlignVCenter | Qt::AlignLeft,
                   _paused ? "⏸ TẠM DỪNG — Click / Kéo vùng trên ảnh" : ("● " + _source_badge));

        if (!_poses.empty() && _poses.front().valid) {
            const auto& pr = _poses.front();
            QString bot = QString("X:%1mm  Y:%2mm  Z:%3mm  |  R:%4° P:%5° Y:%6°")
                              .arg(pr.t[0] * 1000.0, 0, 'f', 1)
                              .arg(pr.t[1] * 1000.0, 0, 'f', 1)
                              .arg(pr.t[2] * 1000.0, 0, 'f', 1)
                              .arg(pr.roll_deg, 0, 'f', 1)
                              .arg(pr.pitch_deg, 0, 'f', 1)
                              .arg(pr.yaw_deg, 0, 'f', 1);
            if (_latency_ms > 0.05) {
                bot += QString("  |  %1 ms").arg(_latency_ms, 0, 'f', 1);
            }
            const qreal bw = std::min(560.0 * s, ir.width() - 20.0);
            const qreal bh = 25.0 * s;
            const QRectF bot_rect(ir.left() + (ir.width() - bw) * 0.5, ir.bottom() - bh - 8.0 * s, bw, bh);
            drawChamferedBanner(p, bot_rect, 4.0 * s, QColor(15, 23, 42, 225), QColor(51, 65, 85));
            p.setPen(QColor(226, 232, 240));
            p.setFont(QFont("JetBrains Mono", std::max(7, static_cast<int>(8.5 * s)), QFont::Bold));
            p.drawText(bot_rect.adjusted(8, 0, -8, 0), Qt::AlignCenter, bot);
        }
    }
    p.restore();

    // Draw Interactive 2D ROI Crop OR Object Selection Rubber-Band cleanly in widget coordinates
    const bool show_roi = (_interaction_mode == InteractionMode::RoiCrop2D) &&
                          ((_dragging) || hasActiveRoi());
    const bool show_sel = (_interaction_mode == InteractionMode::SelectObject) && _dragging;

    if (show_roi) {
        const QRectF rn = _dragging ? QRectF(_drag_start_norm, _drag_cur_norm).normalized() : _roi_norm;
        if (rn.width() > 0.005 && rn.height() > 0.005) {
            const QRectF rw(ir.left() + rn.x() * ir.width(),
                            ir.top() + rn.y() * ir.height(),
                            rn.width() * ir.width(),
                            rn.height() * ir.height());
            QPainterPath outer;
            outer.addRect(ir);
            QPainterPath inner;
            inner.addRect(rw);
            p.fillPath(outer.subtracted(inner), QColor(0, 0, 0, 75));

            p.setPen(QPen(QColor(245, 158, 11), 2.0, Qt::DashLine));
            p.setBrush(Qt::NoBrush);
            p.drawRect(rw);

            const QRectF lbl(rw.left(), std::max(ir.top() + 4.0, rw.top() - 22.0), 195.0, 20.0);
            p.fillRect(lbl, QColor(146, 64, 14, 225));
            p.setPen(QColor(254, 243, 199));
            p.setFont(QFont("JetBrains Mono", 8, QFont::Bold));
            p.drawText(lbl, Qt::AlignCenter, _dragging ? "✂ ĐANG KHOANH 2D ROI..." : "✂ 2D ROI (Chuột phải: Xóa)");
        }
    } else if (show_sel) {
        const QRectF rn = QRectF(_drag_start_norm, _drag_cur_norm).normalized();
        const QRectF rw(ir.left() + rn.x() * ir.width(),
                        ir.top() + rn.y() * ir.height(),
                        rn.width() * ir.width(),
                        rn.height() * ir.height());
        p.setPen(QPen(QColor(16, 185, 129), 2.0, Qt::DashLine));
        p.setBrush(QColor(16, 185, 129, 35));
        p.drawRect(rw);
    }

    p.setPen(QPen(QColor(30, 41, 59), 1.0));
    p.setBrush(Qt::NoBrush);
    p.drawRoundedRect(rect().adjusted(1, 1, -1, -1), 8, 8);
}

void SmartVideoCanvas::mouseDoubleClickEvent(QMouseEvent* e) {
    if (_interaction_mode == InteractionMode::RoiCrop2D && e->button() == Qt::LeftButton) {
        clearRoi();
        return;
    }
    QWidget::mouseDoubleClickEvent(e);
}

void SmartVideoCanvas::mousePressEvent(QMouseEvent* e) {
    if (!_has_frame || _interaction_mode == InteractionMode::None) {
        QWidget::mousePressEvent(e);
        return;
    }
    if (_interaction_mode == InteractionMode::RoiCrop2D && e->button() == Qt::RightButton) {
        clearRoi();
        return;
    }
    if (e->button() == Qt::LeftButton) {
        QPointF n0;
        if (widgetToImageNorm(e->localPos(), n0)) {
            _dragging = true;
            _drag_start_norm = n0;
            _drag_cur_norm = n0;
            update();
            return;
        }
    }
    QWidget::mousePressEvent(e);
}

void SmartVideoCanvas::mouseMoveEvent(QMouseEvent* e) {
    if (_dragging) {
        widgetToImageNorm(e->localPos(), _drag_cur_norm);
        update();
        return;
    }
    QWidget::mouseMoveEvent(e);
}

void SmartVideoCanvas::mouseReleaseEvent(QMouseEvent* e) {
    if (_dragging && e->button() == Qt::LeftButton) {
        _dragging = false;
        widgetToImageNorm(e->localPos(), _drag_cur_norm);
        const QRectF rn = QRectF(_drag_start_norm, _drag_cur_norm).normalized();

        if (_interaction_mode == InteractionMode::RoiCrop2D) {
            if (rn.width() >= 0.03 && rn.height() >= 0.03) {
                _roi_norm = rn;
                _has_roi = true;
            } else {
                _roi_norm = QRectF();
                _has_roi = false;
            }
            update();
            emit roiChanged(_has_roi);
        } else if (_interaction_mode == InteractionMode::SelectObject) {
            const int x0 = static_cast<int>(std::round(rn.left() * _frame_w));
            const int y0 = static_cast<int>(std::round(rn.top() * _frame_h));
            const int rw = static_cast<int>(std::round(rn.width() * _frame_w));
            const int rh = static_cast<int>(std::round(rn.height() * _frame_h));
            update();
            if (rw >= 16 && rh >= 16) {
                emit boxSelected(QRect(x0, y0, rw, rh));
            } else {
                const int px = std::clamp(static_cast<int>(std::round(_drag_start_norm.x() * _frame_w)), 0, std::max(0, _frame_w - 1));
                const int py = std::clamp(static_cast<int>(std::round(_drag_start_norm.y() * _frame_h)), 0, std::max(0, _frame_h - 1));
                emit pointClicked(px, py);
            }
        }
        return;
    }
    QWidget::mouseReleaseEvent(e);
}

} // namespace z2c
