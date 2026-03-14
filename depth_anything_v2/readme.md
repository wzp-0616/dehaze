下面我按文件把**每个函数 / 类的作用、输入、输出**都拆开讲。你给的这几份代码基本对应 Depth Anything V2 里的三部分：

* `dinov2.py`：主干网络 ViT 编码器 
* `dpt.py`：深度估计头和整体模型封装 
* `blocks.py`：特征融合模块 
* `transform.py`：图像预处理流程 

我会尽量用“**做什么 → 输入 → 输出 → 补充说明**”的形式来解释。

---

# 1. `dinov2.py`

这个文件实现的是 **DINOv2 Vision Transformer 编码器**。它的核心职责是：
把输入图像切成 patch，送进 Transformer，输出 patch token / cls token / 中间层特征，供后面的深度头使用。

---

## 1.1 `named_apply(fn, module, name="", depth_first=True, include_root=False)`

### 功能

递归遍历一个 `nn.Module` 及其所有子模块，并对每个模块执行给定函数 `fn`。常用于**统一初始化权重**。代码里在 `init_weights()` 中被调用。

### 输入

* `fn: Callable`
  要应用到每个模块上的函数。调用形式是 `fn(module=..., name=...)`
* `module: nn.Module`
  要遍历的根模块
* `name: str=""`
  当前模块名称前缀
* `depth_first: bool=True`
  是否采用深度优先、先处理子模块再处理当前模块
* `include_root: bool=False`
  是否把当前根模块自身也传给 `fn`

### 输出

* 返回原始 `module`

### 补充

它本身不改变前向逻辑，只是一个**工具函数**。当前文件里主要给 `init_weights_vit_timm` 做权重初始化用。

---

## 1.2 `class BlockChunk(nn.ModuleList)`

### 功能

把一组 Transformer block 包装成一个模块，并在 `forward` 中**按顺序串行执行**。
主要用于把很多 block 分块，方便 FSDP / 模块管理。

### `forward(self, x)`

#### 输入

* `x`：通常是 token 序列张量
  常见形状是 `[B, N, C]`

  * `B`：batch size
  * `N`：token 数
  * `C`：embedding 维度

#### 输出

* 返回依次经过每个子 block 后的 `x`

### 补充

它没有引入新结构，只是把若干 block 打包执行。

---

## 1.3 `class DinoVisionTransformer(nn.Module)`

这是整个 `dinov2.py` 里最重要的类。

### 总体功能

实现一个 DINOv2 风格的 Vision Transformer，包括：

* patch embedding
* cls token / register token / position embedding
* 多层 Transformer block
* 提取最终特征或中间层特征

它是 Depth Anything V2 的**编码器 backbone**。

---

## 1.3.1 `__init__(...)`

### 功能

初始化模型结构和参数。

### 主要输入参数

* `img_size=224`：输入图像尺寸
* `patch_size=16`：patch 大小
* `in_chans=3`：输入通道数
* `embed_dim=768`：token embedding 维度
* `depth=12`：Transformer block 层数
* `num_heads=12`：注意力头数
* `mlp_ratio=4.0`：FFN 隐层倍率
* `qkv_bias=True`：Q/K/V 是否有偏置
* `ffn_bias=True`：FFN 是否有偏置
* `proj_bias=True`：attention 输出投影是否有偏置
* `drop_path_rate=0.0`：stochastic depth 比例
* `drop_path_uniform=False`：每层 drop path 是否相同
* `init_values=None`：layer scale 初值
* `embed_layer=PatchEmbed`：patch embedding 类
* `act_layer=nn.GELU`：激活函数
* `block_fn=Block`：Transformer block 类
* `ffn_layer="mlp"`：FFN 类型，可选 `"mlp"`, `"swiglu"`, `"swiglufused"`, `"identity"`
* `block_chunks=1`：把 block 分成几块
* `num_register_tokens=0`：额外 register token 数
* `interpolate_antialias=False`：位置编码插值时是否抗锯齿
* `interpolate_offset=0.1`：位置编码插值偏移量

### 输出

* 无显式返回；完成模型成员初始化

### 内部构造出的关键成员

* `self.patch_embed`：图像转 patch token
* `self.cls_token`：分类 token
* `self.pos_embed`：位置编码
* `self.register_tokens`：可选 register token
* `self.blocks`：Transformer blocks
* `self.norm`：最终 LayerNorm
* `self.head`：输出头，这里默认 `nn.Identity()`
* `self.mask_token`：mask token

### 补充

这里的 `ffn_layer` 会根据字符串映射成不同 FFN 实现；`blocks_list` 会按 `depth` 生成一串 block。`block_chunks > 0` 时会把 block 再分组包装成 `BlockChunk`。

---

## 1.3.2 `init_weights(self)`

### 功能

初始化模型权重。

### 输入

* 无

### 输出

* 无

### 做了什么

* 用截断正态初始化 `pos_embed`
* 正态初始化 `cls_token`
* 若有 `register_tokens` 也初始化
* 递归调用 `named_apply(init_weights_vit_timm, self)` 初始化线性层

### 补充

这属于**参数初始化逻辑**，不参与前向推理。

---

## 1.3.3 `interpolate_pos_encoding(self, x, w, h)`

### 功能

根据当前输入图像大小，对已有的位置编码 `pos_embed` 做**双三次插值**，适配不同分辨率输入。

### 输入

* `x`：当前 token 序列，通常形状 `[B, N, C]`
* `w`：输入图像宽
* `h`：输入图像高

### 输出

* 返回插值后的位置编码张量
  形状约为 `[1, N, C]`

### 关键逻辑

* 若当前 patch 数与原始一致且 `w == h`，直接返回 `self.pos_embed`
* 否则把 patch 部分的位置编码 reshape 成二维网格
* 根据 `w // patch_size` 和 `h // patch_size` 计算新 patch 网格大小
* 用 `nn.functional.interpolate(..., mode="bicubic")` 做插值
* 最后再把 cls token 位置编码拼回去

### 补充

这是 Vision Transformer 支持**可变输入尺寸**的关键函数。

---

## 1.3.4 `prepare_tokens_with_masks(self, x, masks=None)`

### 功能

把输入图像转换成 Transformer 可处理的 token 序列。
包括：

1. patch embedding
2. 可选 mask token 替换
3. 拼接 cls token
4. 加位置编码
5. 可选插入 register tokens



### 输入

* `x`：输入图像张量，形状一般为 `[B, C, H, W]`
* `masks=None`：可选 mask，通常与 patch 数对应，用于 masked input

### 输出

* token 序列张量，形状大致为 `[B, 1 + reg_num + num_patches, embed_dim]`

### 补充

这是**图像进入 Transformer 前的统一入口**。后续很多函数先调用它。

---

## 1.3.5 `forward_features_list(self, x_list, masks_list)`

### 功能

支持**输入是一个图像列表**的场景，对每张图分别准备 token，再通过共享 blocks 处理，最后逐个返回特征字典。

### 输入

* `x_list`：图像张量列表
* `masks_list`：对应 mask 列表

### 输出

* 列表，每个元素是一个字典，包含：

  * `"x_norm_clstoken"`：归一化后的 cls token，形状 `[B, C]`
  * `"x_norm_regtokens"`：归一化后的 register tokens
  * `"x_norm_patchtokens"`：归一化后的 patch tokens
  * `"x_prenorm"`：归一化前 token
  * `"masks"`：对应 mask

### 补充

这部分更偏高级用法，Depth Anything 里主流程更常用单张 tensor 的 `forward_features`。

---

## 1.3.6 `forward_features(self, x, masks=None)`

### 功能

执行 backbone 的主特征提取流程。

### 输入

* `x`：输入图像张量 `[B, C, H, W]`，也可以是 list
* `masks=None`：可选 mask

### 输出

* 若 `x` 是 list，返回 `forward_features_list(...)` 的结果
* 否则返回一个字典：

  * `"x_norm_clstoken"`：最终层 cls token，`[B, C]`
  * `"x_norm_regtokens"`：最终层 register tokens
  * `"x_norm_patchtokens"`：最终层 patch tokens
  * `"x_prenorm"`：最终层 norm 前 token 序列
  * `"masks"`：输入的 mask

### 补充

这相当于 backbone 的“特征模式”前向，而不是分类头输出。

---

## 1.3.7 `_get_intermediate_layers_not_chunked(self, x, n=1)`

### 功能

在**未分块 blocks** 的情况下，提取中间层输出。
可取最后 `n` 层，也可取指定层索引列表。

### 输入

* `x`：输入图像张量 `[B, C, H, W]`
* `n=1`：

  * 若是整数，表示取最后 `n` 层
  * 若是序列，表示取指定 block 索引

### 输出

* 一个列表，里面是被选中的层输出 token 序列，每个元素形状一般 `[B, N, C]`

### 补充

Depth Anything V2 就是靠“抽取多层中间特征”来给 DPT 头做多尺度融合。

---

## 1.3.8 `_get_intermediate_layers_chunked(self, x, n=1)`

### 功能

和上一个函数类似，但用于 `self.blocks` 被 chunk 后的情况。

### 输入

* 同 `_get_intermediate_layers_not_chunked`

### 输出

* 同样返回被选中的层输出列表

### 补充

只是为了兼容 `block_chunks > 0` 的实现差异。

---

## 1.3.9 `get_intermediate_layers(self, x, n=1, reshape=False, return_class_token=False, norm=True)`

### 功能

统一对外接口：提取指定中间层，并可选：

* 是否做 norm
* 是否把 patch tokens reshape 回 feature map
* 是否同时返回 class token

这是 `DepthAnythingV2.forward()` 里直接调用的函数。

### 输入

* `x: torch.Tensor`：输入图像 `[B, C, H, W]`
* `n: int | Sequence`：

  * int：取最后 n 层
  * Sequence：取指定层编号
* `reshape: bool=False`：是否 reshape 成 `[B, C, H_p, W_p]`
* `return_class_token: bool=False`：是否返回 class token
* `norm=True`：是否对输出做 LayerNorm

### 输出

* 默认返回 `tuple(outputs)`
* 若 `return_class_token=True`，返回形如：

  * `((patch_tokens_1, cls_token_1), ..., (patch_tokens_k, cls_token_k))`

若 `reshape=False`，`patch_tokens_i` 通常是 `[B, num_patches, C]`
若 `reshape=True`，则是 `[B, C, H_p, W_p]`

### 补充

这是**Depth head 最依赖的接口**。它让 ViT 输出像 CNN 多尺度特征那样被后续解码器使用。

---

## 1.3.10 `forward(self, *args, is_training=False, **kwargs)`

### 功能

定义模块默认前向行为。

### 输入

* `*args, **kwargs`：传给 `forward_features`
* `is_training=False`

### 输出

* 若 `is_training=True`：返回 `forward_features(...)` 的完整字典
* 否则：返回 `self.head(ret["x_norm_clstoken"])`

### 补充

因为 `self.head = nn.Identity()`，所以默认输出其实就是最终层的 cls token。
但在 Depth Anything V2 中，一般不会直接用这个 `forward` 做最终深度输出，而是调用 `get_intermediate_layers()`。

---

## 1.4 `init_weights_vit_timm(module, name="")`

### 功能

按 timm/ViT 风格初始化线性层权重。

### 输入

* `module: nn.Module`
* `name: str=""`

### 输出

* 无

### 逻辑

若 `module` 是 `nn.Linear`：

* 权重：截断正态初始化
* 偏置：置零

---

## 1.5 `vit_small(...) / vit_base(...) / vit_large(...) / vit_giant2(...)`

这几个函数本质上都是**模型构造器**。

### 功能

根据不同规模，返回一个配置好的 `DinoVisionTransformer`。

### 输入

* `patch_size=16`
* `num_register_tokens=0`
* `**kwargs`

### 输出

* 一个 `DinoVisionTransformer` 实例

### 不同点

* `vit_small`

  * `embed_dim=384`
  * `depth=12`
  * `num_heads=6`
* `vit_base`

  * `embed_dim=768`
  * `depth=12`
  * `num_heads=12`
* `vit_large`

  * `embed_dim=1024`
  * `depth=24`
  * `num_heads=16`
* `vit_giant2`

  * `embed_dim=1536`
  * `depth=40`
  * `num_heads=24`

---

## 1.6 `DINOv2(model_name)`

### 功能

根据字符串名称创建对应规模的 DINOv2 backbone，并附带固定配置。

### 输入

* `model_name`

  * `"vits"`
  * `"vitb"`
  * `"vitl"`
  * `"vitg"`

### 输出

* 对应规模的 `DinoVisionTransformer` 实例

### 固定配置

* `img_size=518`
* `patch_size=14`
* `init_values=1.0`
* `ffn_layer="mlp"` 或 `"swiglufused"`
* `block_chunks=0`
* `num_register_tokens=0`
* `interpolate_antialias=False`
* `interpolate_offset=0.1`

### 补充

Depth Anything V2 默认就是建立在这个 14×14 patch 的 DINOv2 编码器上。

---

# 2. `dpt.py`

这个文件负责把 DINOv2 backbone 提取的中间层特征，变成**深度图输出**。

---

## 2.1 `_make_fusion_block(features, use_bn, size=None)`

### 功能

构造一个 `FeatureFusionBlock` 实例，作为上采样与特征融合单元。

### 输入

* `features`：特征通道数
* `use_bn`：是否用 BatchNorm
* `size=None`：可选的目标尺寸

### 输出

* 一个 `FeatureFusionBlock`

---

## 2.2 `class ConvBlock(nn.Module)`

### 功能

一个简单的卷积块：`Conv2d + BatchNorm2d + ReLU`。

### `__init__(self, in_feature, out_feature)`

#### 输入

* `in_feature`：输入通道数
* `out_feature`：输出通道数

#### 输出

* 无，完成模块构造

### `forward(self, x)`

#### 输入

* `x`：特征图 `[B, C, H, W]`

#### 输出

* 经过卷积块后的特征图，形状 `[B, out_feature, H, W]`

### 补充

这段代码里这个类**定义了但没有被实际使用**。

---

## 2.3 `class DPTHead(nn.Module)`

这是深度估计头。

### 总体功能

把 backbone 取出的 4 个中间层特征：

1. 投影到指定通道数
2. 调整分辨率
3. 通过 DPT 式逐级融合
4. 输出单通道深度图

---

## 2.3.1 `__init__(...)`

### 输入

* `in_channels`：ViT token 的通道维度，例如 `768/1024/...`
* `features=256`：融合阶段的统一通道数
* `use_bn=False`：融合块里是否使用 BN
* `out_channels=[256, 512, 1024, 1024]`：4 个层级先映射到的通道数
* `use_clstoken=False`：是否使用 class token 参与 readout

### 输出

* 无，完成 head 结构构建

### 内部关键模块

#### 1）`self.projects`

4 个 `1x1 Conv2d`，把每一层 token 特征映射成指定通道数。

#### 2）`self.resize_layers`

对 4 个层级做不同的尺度变换：

* 第 1 层：`ConvTranspose2d(kernel=4, stride=4)`，放大 4 倍
* 第 2 层：`ConvTranspose2d(kernel=2, stride=2)`，放大 2 倍
* 第 3 层：`Identity()`，不变
* 第 4 层：`Conv2d(stride=2)`，降采样 2 倍

这样做的目的是把来自不同 Transformer 层的特征调整到更合理的多尺度空间分辨率。

#### 3）`self.readout_projects`

只有 `use_clstoken=True` 时才创建。
把 patch token 和扩展后的 cls token 拼接后，经 `Linear + GELU` 再映射回原通道维。

#### 4）`self.scratch = _make_scratch(...)`

建立 4 个 `layer?_rn` 卷积，把不同层级统一变成 `features` 通道。

#### 5）`self.scratch.refinenet1~4`

4 个 `FeatureFusionBlock`，用于逐级融合。

#### 6）输出层

* `output_conv1`：`256 -> 128`
* `output_conv2`：`128 -> 32 -> 1`，最后输出单通道深度图，并有 `ReLU`

---

## 2.3.2 `forward(self, out_features, patch_h, patch_w)`

### 功能

把 backbone 的 4 层中间输出解码成深度图。

### 输入

* `out_features`：4 个中间层特征
  每个元素通常是 `(patch_tokens, cls_token)`，因为上游调用了 `return_class_token=True`

  * `patch_tokens`：形状 `[B, N, C]`
  * `cls_token`：形状 `[B, C]`
* `patch_h`：patch 网格高度，通常等于 `H // 14`
* `patch_w`：patch 网格宽度，通常等于 `W // 14`

### 输出

* `out`：单通道深度预测图，形状 `[B, 1, patch_h*14, patch_w*14]`

### 详细步骤

#### 第一步：处理每层 Transformer 特征

对每个层级：

* 若 `use_clstoken=True`

  * 将 `cls_token` 扩展成与 patch token 数量相同
  * 与 patch token 在最后一维拼接
  * 经 `readout_projects[i]` 融合
* 否则直接取 `x[0]`，也就是 patch tokens

然后：

* `permute + reshape`：从 `[B, N, C]` 变为 `[B, C, patch_h, patch_w]`
* 经过 `self.projects[i]`
* 再经过 `self.resize_layers[i]`

得到四个尺度的特征图 `layer_1 ~ layer_4`。

#### 第二步：统一通道

调用：

* `layer_1_rn = self.scratch.layer1_rn(layer_1)`
* ...
* `layer_4_rn = self.scratch.layer4_rn(layer_4)`

统一成相同通道数 `features`。

#### 第三步：逐级融合

* `path_4 = refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])`
* `path_3 = refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])`
* `path_2 = refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])`
* `path_1 = refinenet1(path_2, layer_1_rn)`

这一步是 DPT 风格的 coarse-to-fine 融合。

#### 第四步：输出深度图

* `output_conv1(path_1)`
* 双线性插值到 `(patch_h*14, patch_w*14)`
* `output_conv2(...)`

得到单通道深度输出。

---

## 2.4 `class DepthAnythingV2(nn.Module)`

这是整个 Depth Anything V2 的封装类。

### 总体功能

组合：

* DINOv2 编码器
* DPT 深度头

最终输入一张图，输出深度图。

---

## 2.4.1 `__init__(...)`

### 输入

* `encoder='vitl'`
* `features=256`
* `out_channels=[256, 512, 1024, 1024]`
* `use_bn=False`
* `use_clstoken=False`

### 输出

* 无，完成模型初始化

### 关键成员

* `self.intermediate_layer_idx`
  规定不同 backbone 要抽取哪几层中间特征：

  * `vits / vitb`: `[2, 5, 8, 11]`
  * `vitl`: `[4, 11, 17, 23]`
  * `vitg`: `[9, 19, 29, 39]`
* `self.pretrained = DINOv2(model_name=encoder)`
  主干网络
* `self.depth_head = DPTHead(...)`
  深度头

---

## 2.4.2 `forward(self, x)`

### 功能

模型主前向：输入图像，输出深度图。

### 输入

* `x`：图像张量，形状一般 `[B, 3, H, W]`

### 输出

* `depth.squeeze(1)`：形状 `[B, H, W]`

### 步骤

1. 计算 patch 网格：

   * `patch_h = H // 14`
   * `patch_w = W // 14`
2. 从 backbone 取 4 个中间层：

   * `self.pretrained.get_intermediate_layers(..., return_class_token=True)`
3. 送进 `depth_head`
4. 对结果再做一次 `F.relu`
5. 去掉 channel 维，返回 `[B, H, W]`

### 补充

这个输出是**相对深度图**，不是带真实米制单位的绝对深度。代码本身也没有做 metric depth 标定。

---

## 2.4.3 `infer_image(self, raw_image, input_size=518)`

### 功能

给单张原始 OpenCV 图像做推理，直接返回 numpy 深度图。
这是更方便部署/调用的接口。

### 输入

* `raw_image`：原始图像，通常是 OpenCV 读入的 BGR ndarray，形状 `[H, W, 3]`
* `input_size=518`：推理时目标输入尺寸

### 输出

* `depth.cpu().numpy()`：形状 `[H, W]` 的 numpy 数组

### 步骤

1. `image, (h, w) = self.image2tensor(raw_image, input_size)`
2. `depth = self.forward(image)`
3. 把深度图插值回原图尺寸 `(h, w)`
4. 返回 numpy

### 补充

这个函数被 `@torch.no_grad()` 修饰，表示推理时不计算梯度。

---

## 2.4.4 `image2tensor(self, raw_image, input_size=518)`

### 功能

把原始图像转换为模型输入 tensor。

### 输入

* `raw_image`：OpenCV 格式原图，BGR，`[H, W, 3]`
* `input_size=518`

### 输出

* `image`：模型输入 tensor，形状 `[1, 3, H', W']`
* `(h, w)`：原图尺寸

### 预处理步骤

1. 创建 `Compose([...])`

   * `Resize(...)`
   * `NormalizeImage(...)`
   * `PrepareForNet()`
2. 保存原图大小 `h, w`
3. BGR 转 RGB，并除以 `255.0`
4. 执行 transform
5. `torch.from_numpy(...).unsqueeze(0)` 得到 batch tensor
6. 自动放到设备：

   * CUDA
   * 否则 MPS
   * 否则 CPU

### 补充

输出尺寸 `H', W'` 不一定正好是 `518×518`，因为这里设置了：

* `keep_aspect_ratio=True`
* `ensure_multiple_of=14`
* `resize_method='lower_bound'`

所以它会保证尺寸至少达到 518，同时适配 14 的倍数。

---

# 3. `blocks.py`

这个文件是解码器里用到的基础模块。

---

## 3.1 `_make_scratch(in_shape, out_shape, groups=1, expand=False)`

### 功能

创建一个临时模块 `scratch`，里面放若干 `Conv2d`，把不同层级的特征都映射到统一通道数。

### 输入

* `in_shape`：输入各层的通道数列表，如 `[256, 512, 1024, 1024]`
* `out_shape`：输出基础通道数
* `groups=1`
* `expand=False`：若为 `True`，越深层通道会越大

### 输出

* 一个 `nn.Module` 对象，内部包含：

  * `layer1_rn`
  * `layer2_rn`
  * `layer3_rn`
  * `layer4_rn`（若有 4 层）

### 补充

在 `DPTHead` 中，它被用来把四层特征统一到 `features=256` 通道。

---

## 3.2 `class ResidualConvUnit(nn.Module)`

### 功能

一个残差卷积单元：

* 激活
* 卷积
* 可选 BN
* 激活
* 卷积
* 可选 BN
* 再与输入做残差相加



---

## 3.2.1 `__init__(self, features, activation, bn)`

### 输入

* `features`：输入/输出通道数
* `activation`：激活函数模块
* `bn`：是否启用 BatchNorm

### 输出

* 无

### 结构

* `conv1`
* `conv2`
* `bn1`, `bn2`（可选）
* `skip_add`

---

## 3.2.2 `forward(self, x)`

### 输入

* `x`：特征图 `[B, C, H, W]`

### 输出

* 与输入同形状的特征图 `[B, C, H, W]`

### 逻辑

`x -> act -> conv1 -> bn? -> act -> conv2 -> bn? -> residual add`

### 补充

这是一个标准的轻量残差 refinement 单元。

---

## 3.3 `class FeatureFusionBlock(nn.Module)`

### 功能

做**特征融合 + 上采样**。
它是 DPTHead 中逐级融合的核心模块。

---

## 3.3.1 `__init__(...)`

### 输入

* `features`：输入通道数
* `activation`：激活函数
* `deconv=False`
* `bn=False`
* `expand=False`
* `align_corners=True`
* `size=None`

### 输出

* 无

### 内部模块

* `out_conv`：`1x1 Conv`
* `resConfUnit1`
* `resConfUnit2`

### 说明

* 若 `expand=True`，输出通道会减半
* 默认通过插值上采样，而不是反卷积

---

## 3.3.2 `forward(self, *xs, size=None)`

### 输入

可传 1 个或 2 个特征：

* `xs[0]`：主路径输入
* `xs[1]`：可选的跳连特征
* `size=None`：指定输出空间尺寸

### 输出

* 融合并上采样后的特征图

### 逻辑

1. 先取 `output = xs[0]`
2. 若有第二个输入：

   * `res = self.resConfUnit1(xs[1])`
   * `output = output + res`
3. `output = self.resConfUnit2(output)`
4. 插值上采样：

   * 若未给 `size`，默认 `scale_factor=2`
   * 否则插值到指定大小
5. 经 `out_conv`

### 补充

这就是 DPT 里的“从深到浅逐级恢复分辨率并融合浅层信息”的核心。

---

# 4. `transform.py`

这个文件负责输入图像预处理。

---

## 4.1 `class Resize`

### 功能

把输入样本中的图像，及可选的深度图/掩膜，按指定策略缩放。

---

## 4.1.1 `__init__(...)`

### 输入

* `width`
* `height`
* `resize_target=True`
* `keep_aspect_ratio=False`
* `ensure_multiple_of=1`
* `resize_method="lower_bound"`
* `image_interpolation_method=cv2.INTER_AREA`

### 输出

* 无

### 参数含义

* `resize_target=True`：不仅图像，还会同步缩放 `depth` 和 `mask`
* `keep_aspect_ratio=True`：保持宽高比
* `ensure_multiple_of=14` 这种设置很适合 ViT patch
* `resize_method`

  * `"lower_bound"`：结果尺寸至少不小于目标尺寸
  * `"upper_bound"`：结果尺寸不超过目标尺寸
  * `"minimal"`：尽量少缩放

---

## 4.1.2 `constrain_to_multiple_of(self, x, min_val=0, max_val=None)`

### 功能

把某个尺寸值调整为指定倍数的最近整数。

### 输入

* `x`：待调整尺寸
* `min_val=0`
* `max_val=None`

### 输出

* 调整后的整数尺寸

### 补充

在 Depth Anything V2 中用于保证输入高宽是 `14` 的倍数。

---

## 4.1.3 `get_size(self, width, height)`

### 功能

根据目标尺寸、缩放策略和是否保持宽高比，计算最终 resize 后的 `(new_width, new_height)`。

### 输入

* `width`：原宽
* `height`：原高

### 输出

* `(new_width, new_height)`

### 补充

这是 `Resize.__call__` 的尺寸决策核心。

---

## 4.1.4 `__call__(self, sample)`

### 功能

对样本字典进行 resize。

### 输入

* `sample`：字典，至少包含

  * `"image"`：`H×W×C`
    还可能包含
  * `"depth"`
  * `"mask"`

### 输出

* 更新后的 `sample`

### 逻辑

* 调用 `get_size(...)`
* 对 `sample["image"]` 用 `cv2.resize`
* 若 `resize_target=True`，也同步 resize depth 和 mask

---

## 4.2 `class NormalizeImage`

### 功能

按给定均值和标准差对图像做归一化。

---

## 4.2.1 `__init__(self, mean, std)`

### 输入

* `mean`
* `std`

### 输出

* 无

---

## 4.2.2 `__call__(self, sample)`

### 输入

* `sample`：字典，包含 `"image"`

### 输出

* 归一化后的 `sample`

### 逻辑

`sample["image"] = (image - mean) / std`

---

## 4.3 `class PrepareForNet`

### 功能

把 numpy 图像整理成适合神经网络输入的格式。

---

## 4.3.1 `__init__(self)`

无特殊逻辑。

---

## 4.3.2 `__call__(self, sample)`

### 输入

* `sample`：字典，包含 `"image"`，可能还包含 `"depth"`、`"mask"`

### 输出

* 处理后的 `sample`

### 主要操作

* 把图像从 `HWC` 转成 `CHW`
* 转为连续内存
* 转 `float32`
* `depth` / `mask` 也转为连续 `float32`

### 补充

这是送入 `torch.from_numpy(...)` 前的最后一步。

---

# 5. 整体调用链

把这几份代码串起来看，完整流程是：

## 输入阶段

`DepthAnythingV2.infer_image(raw_image)`
→ `image2tensor(raw_image)`
→ `Resize` / `NormalizeImage` / `PrepareForNet` 预处理

## 编码阶段

`DepthAnythingV2.forward(x)`
→ `self.pretrained.get_intermediate_layers(...)`
→ `DinoVisionTransformer.prepare_tokens_with_masks(...)`
→ 多层 Transformer blocks
→ 取 4 个中间层输出

## 解码阶段

`self.depth_head(features, patch_h, patch_w)`
→ token reshape 成 feature map
→ 通道投影 + 尺度调整
→ `FeatureFusionBlock` 逐级融合
→ 输出单通道深度图

## 输出阶段

* `forward(x)` 返回 `[B, H, W]`
* `infer_image(raw_image)` 返回 numpy 深度图 `[H, W]` 

---

# 6. 你最需要抓住的几个核心点

### `dinov2.py`

负责**提特征**，尤其是中间层 token 特征。

### `dpt.py`

负责把 ViT token 特征变成**像素级深度图**。

### `blocks.py`

提供 DPT 头中的**融合与上采样模块**。

### `transform.py`

负责**输入图像预处理**。

---

# 7. 一个最简输入输出总结表

| 组件                                              | 输入               | 输出                 | 作用  |
| ----------------------------------------------- | ---------------- | ------------------ | --- |
| `image2tensor`                                  | OpenCV图像 `H×W×3` | Tensor `1×3×H'×W'` | 预处理 |
| `DinoVisionTransformer.get_intermediate_layers` |                  |                    |     |
