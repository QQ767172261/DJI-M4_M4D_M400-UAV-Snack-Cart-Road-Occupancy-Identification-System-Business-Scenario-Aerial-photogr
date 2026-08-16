智慧飞行-大疆无人机M4系列机载算法【小吃车违规占道经营识别】![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0ea29b3afeca403e8da7aec8ac1aa8cb.png)

1、支持M4系列、M4D系列、M400型号
2、提供设备SN码即可远程下发部署，提供部署支持
3、识别提供1类告警标签：小吃车，
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3caf14287dd94661b3d165e1a333e7b7.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2ac54d4daab340f2bd9da3fd6d0aafb5.png)
# 大疆M4/M4D/M400 无人机小吃车占道识别系统
>业务场景：航拍识别道路**小吃车违规占道经营**，机载AI告警输出，单类别：`snack_cart`小吃车

## 数据集yaml配置 snack_cart.yaml
```yaml
nc: 1
names:
  0: snack_cart

train: ./datasets/snack_cart/images/train
val: ./datasets/snack_cart/images/val
test: ./datasets/snack_cart/images/test
```

## YOLOv11n训练代码 train_snack.py
```python
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11n.pt")

    results = model.train(
        data="snack_cart.yaml",
        epochs=65,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        conf=0.25,
        iou=0.45,
        project="uav_snack_cart",
        name="m4_air_exp"
    )
    #验证评估
    metrics = model.val()
    print(f"mAP50‑95:{metrics.box.map}")

    #本地图片推理
    model.predict(source="./test_images", save=True, conf=0.35)
```

## 机载业务逻辑简易Python模拟代码（模拟大疆机载SDK业务流程）
>功能：读取无人机回传图像，检测小吃车，触发告警，输出目标坐标、数量，适配M4/M4D/M400业务下发
```python
from ultralytics import YOLO
import time

class UavSnackCartDetect:
    def __init__(self,weight_path="./weights/best.pt",conf_thresh=0.35):
        self.model = YOLO(weight_path)
        self.conf_thresh = conf_thresh

    def detect_frame(self,frame):
        """输入无人机实时帧，返回检测结果、告警标志"""
        outputs = self.model.predict(frame,conf=self.conf_thresh,save=False,verbose=False)[0]
        detect_list = []
        alert_flag = False
        for box in outputs.boxes:
            cls_id = int(box.cls)
            cls_name = outputs.names[cls_id]
            conf = float(box.conf)
            x1,y1,x2,y2 = map(int,box.xyxy[0])
            detect_list.append({
                "class":cls_name,
                "confidence":conf,
                "bbox":[x1,y1,x2,y2]
            })
            alert_flag = True #识别到小吃车，触发占道告警
        result = {
            "alert":alert_flag,
            "target_count":len(detect_list),
            "targets":detect_list,
            "timestamp":time.time()
        }
        return result

if __name__ == "__main__":
    detect_engine = UavSnackCartDetect()
    #传入无人机回传图片
    import cv2
    img = cv2.imread("uav_sample.jpg")
    res = detect_engine.detect_frame(img)
    print("检测输出结果：",res)
    if res["alert"]:
        print(f"【告警】检测到小吃车占道，数量：{res['target_count']}")
```

## PyQt5地面站简易演示代码（模拟地面接收无人机告警）
```python
import sys
import cv2
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
from PyQt5.QtCore import *

class GroundStation(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("无人机小吃车占道识别地面演示端")
        self.resize(1000,700)
        self.detect = UavSnackCartDetect()

        self.img_label = QLabel()
        self.img_label.setFixedSize(700,520)
        self.alert_text = QTextEdit()
        self.alert_text.setReadOnly(True)
        self.btn_open = QPushButton("加载无人机航拍图像")
        self.btn_open.clicked.connect(self.load_uav_img)

        v_layout = QVBoxLayout()
        v_layout.addWidget(self.img_label)
        v_layout.addWidget(self.btn_open)
        v_layout.addWidget(QLabel("告警日志"))
        v_layout.addWidget(self.alert_text)

        central_widget = QWidget()
        central_widget.setLayout(v_layout)
        self.setCentralWidget(central_widget)

    def load_uav_img(self):
        file,_ = QFileDialog.getOpenFileName(self,"选择航拍图片","","*.jpg *.png")
        if not file:
            return
        img = cv2.imread(file)
        rgb_img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        detect_res = self.detect.detect_frame(img)

        for obj in detect_res["targets"]:
            x1,y1,x2,y2 = obj["bbox"]
            cv2.rectangle(rgb_img,(x1,y1),(x2,y2),(255,120,0),2)
            cv2.putText(rgb_img,f"{obj['class']} {obj['confidence']:.2f}",
                        (x1,y1-8),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,120,0),1)

        log = f"[{QDateTime.currentDateTime().toString('hh:mm:ss')}] 告警状态:{detect_res['alert']} 目标数:{detect_res['target_count']}\n"
        self.alert_text.append(log)

        q_img = QImage(rgb_img.data,rgb_img.shape[1],rgb_img.shape[0],QImage.Format_RGB888)
        self.img_label.setPixmap(QPixmap.fromImage(q_img).scaled(self.img_label.size(),Qt.KeepAspectRatio))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = GroundStation()
    win.show()
    sys.exit(app.exec_())
```

## 环境依赖
```bash
pip install ultralytics opencv-python pyqt5
```

## 说明
1. 模型训练完成后，可针对大疆M4/M4D/M400做模型转换（rknn/onnx）用于机载部署；提供设备SN码远程下发部署；
2. 告警输出：识别到`snack_cart`小吃车即输出占道告警，返回目标数量、图像坐标、时间戳；
3. 适配场景：城市道路无人机巡检，识别流动小吃车违规占道经营。

## 关键词
大疆M400，M4，M4D，无人机机载AI，小吃车识别，占道经营检测，城市巡检，低空治理，YOLO机载部署

## 备选标题
1. 大疆M4系列无人机机载小吃车占道经营目标识别算法
2. 城市低空治理‑无人机航拍小吃车违规占道检测数据集与算法
3. 适配M400机载端小吃车流动摊贩识别检测系统


