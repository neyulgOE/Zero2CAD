#include "Zero2CADMainWindow.h"
#include <QApplication>

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    z2c::Zero2CADMainWindow win;
    win.show();
    return app.exec();
}
