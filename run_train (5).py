import torch
import torch.nn as nn
import torchvision
from pathlib import Path
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.models.yolo.detect import DetectionTrainer

# 导入你最新版修复了 torch.eye(3) 的 EMV 模块
from EMV import EMV 

class EMV_YOLOv8_Model(DetectionModel):
    def __init__(self, cfg='yolov8n.yaml', ch=3, nc=None, verbose=True):
        super().__init__(cfg, ch, nc, verbose)
        self.emv = EMV() 

    def forward(self, x, *args, **kwargs):
        if isinstance(x, dict):
            return super().forward(x, *args, **kwargs)

        if not hasattr(self, 'emv'):
            return super().forward(x, *args, **kwargs)

        l, r, l_high, r_high, img_enhanced = self.emv(x)
        
        # 截断并对齐数据类型
        img_enhanced = torch.clamp(img_enhanced, 0.0, 1.0).to(x.dtype)
        
        # 【核心修复】：只有在训练阶段，才挂载庞大的张量
        if self.training:
            self.orig_x = x.clone()
            self.emv_l = l
            self.emv_r = r
            self.emv_enhanced = img_enhanced 

        return super().forward(img_enhanced, *args, **kwargs)


class EMV_v8DetectionLoss(v8DetectionLoss):
    def __init__(self, model):
        super().__init__(model)
        self.mse_loss = nn.MSELoss()
        self.loss_factor = 10.0  
        self.print_count = 0  

    def __call__(self, preds, batch):
        yolo_loss, loss_items = super().__call__(preds, batch)

        l = self.model.emv_l
        r = self.model.emv_r
        orig_x = self.model.orig_x
        
        loss_decom = self.mse_loss(l * r, orig_x) * self.loss_factor
        
        # 每 100 个 Batch 打印一次对比，安全且不依赖 YOLO 底层变量
        if self.print_count % 100 == 0:
            print(f"\n[Loss Debug] YOLO Det Loss: {yolo_loss.item():.4f} | EMV Decom Loss: {loss_decom.item():.4f}")
        self.print_count += 1

        total_loss = yolo_loss + loss_decom
        return total_loss, loss_items


# 1. 升级版可视化与清理回调（用于训练阶段）
def save_emv_debug_images_and_cleanup(trainer):
    model = trainer.model
    
    # --- 画图逻辑保持不变 ---
    if not hasattr(trainer, 'last_saved_epoch'):
        trainer.last_saved_epoch = -1
        
    if trainer.epoch > trainer.last_saved_epoch:
        trainer.last_saved_epoch = trainer.epoch 
        if hasattr(model, 'orig_x') and model.orig_x is not None:
            debug_dir = Path(trainer.save_dir) / 'emv_debug'
            debug_dir.mkdir(parents=True, exist_ok=True)
            
            num_imgs = min(8, model.orig_x.shape[0])
            orig_imgs = model.orig_x[:num_imgs].detach().cpu()
            enh_imgs = model.emv_enhanced[:num_imgs].detach().cpu()
            
            grid = torch.cat([orig_imgs, enh_imgs], dim=0)
            save_path = debug_dir / f'epoch_{trainer.epoch}.jpg'
            torchvision.utils.save_image(grid, save_path, nrow=num_imgs, normalize=False)
            print(f"\n[Debug Info] 第 {trainer.epoch} 轮 EMV 增强对比图已保存至 {save_path}")

    # --- 【核心修复】：画完图/算完 Loss 后，立刻清空庞大张量 ---
    if hasattr(model, 'orig_x'):
        model.orig_x = None
        model.emv_l = None
        model.emv_r = None
        model.emv_enhanced = None



class EMV_DetectionTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = EMV_YOLOv8_Model(cfg, ch=3, nc=self.data['nc'], verbose=verbose)
        if weights:
            model.load(weights)
        return model

    def get_criterion(self):
        return EMV_v8DetectionLoss(self.model)


if __name__ == '__main__':
    dataset_yaml = 'exdark.yaml' 
    
    trainer = EMV_DetectionTrainer(overrides={
        'task': 'detect',
        'mode': 'train',
        'model': 'yolov8n.pt',   # 【坚守底线】坚持使用 yolov8n 突破极限
        'data': dataset_yaml,
        
        # ==========================================
        # 💡 策略一：拉长周期，打破 COCO 预训练的色彩偏见
        # ==========================================
        'epochs': 100,           # 保持 150 轮，给小模型足够的域适应时间
        'batch': 48,             
        'imgsz': 544,            
        'optimizer': 'SGD',      
        'lr0': 0.001,            
        'momentum': 0.937,       
        'weight_decay': 5e-4,    
        'warmup_epochs': 3.0,
        
        # ==========================================
        # 💡 策略二：修复最后 10 轮掉点的 Bug
        # ==========================================
        'close_mosaic': 10,       # 保持不关马赛克，维持光照分布一致
        
        # ==========================================
        # 💡 策略三：【终极平衡版】给 Nano 模型减负
        # ==========================================
        'hsv_h': 0.0,            # 坚决不碰颜色 (保护 EMV 物理先验)
        'hsv_s': 0.0,       
        'hsv_v': 0.0,       
        'mosaic': 1.0,           # 保持 100% 马赛克 (最强防过拟合底线)
        'mixup': 0.1,            # 【回调】重影概率降回 10%
        'scale': 0.5,            # 【回调】恢复默认缩放，避免目标太小导致特征丢失
        'translate': 0.1,        # 【回调】恢复默认平移
        'degrees': 0.0,          # 【关键回调】彻底关闭旋转！彻底给 300 万参数减负！
    })
    
    # 替换原本的 trainer.add_callback('on_train_batch_end', save_emv_debug_images)
    trainer.add_callback('on_train_batch_end', save_emv_debug_images_and_cleanup)
    
    trainer.train()