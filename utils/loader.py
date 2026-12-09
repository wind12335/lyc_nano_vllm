
import os
from glob import glob #？？
import torch
from torch import nn
from safetensors import safe_open #??


def default_weight_loader(param:nn.Parameter, loaded_weight:torch.Tensor):
    #兜底装载方式：整块直拷（不融合、也不需要 TP 切分的权重走这里）
    param.data.copy_(loaded_weight)

def load_model(model:nn.Module, path:str):
    # 有就取"packed_modules_mapping"(qwen3.py:186-192)，没有就用空字典保底
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    for file in glob(os.path.join(path,"*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            #③ 列出本分片全部名字（此刻仍不读数据）。顺序任意没关系：每块只写自己的区段
            for weight_name in f.keys():
                for k in packed_modules_mapping:
                    if k in weight_name:  #子串判断。实例："q_proj" in "model.layers.0.self_attn.q_proj.weight" ✓
                        #元组拆包：v=模型里的融合参数名(字符串)，
                        # shard_id=区段号("q"/"k"/"v" 或 0/1)——随货同行的"这块碎片属于融合矩阵哪一段"
                        v , shard_id = packed_modules_mapping[k]

                        # ...self_attn.q_proj.weight → ...self_attn.qkv_proj.weight（q/k/v 三个名字都翻译到同一参数）
                        param_name = weight_name.replace(k,v)

                        # 按点分路径逐级下钻（model→layers→0→self_attn→qkv_proj→weight），取出活着的参数对象本身
                        param = model.get_parameter(param_name)

                        # 造参数时把函数当属性挂在了参数身上（self.weight.weight_loader=self.weight_loader），
                        # 所以取属性取下来的是个函数
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)

                        break  # 命中一个就够，跳出 for
                else:  # ★for...else：与 for 对齐（不是 if！）。语义=5个键全试完都没命中才进来
                    param = model.get_parameter(weight_name)   # 名字不翻译，同名直取
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))


                    