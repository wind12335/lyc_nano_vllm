import os
from lyc_nanovllm.user import LLM, SamplingParams
from transformers import AutoTokenizer
# 运行方式：
# source /home/wind12335/.venv/bin/activate
# cd /home/wind12335/workspace/nano-vllm-learning
# python -m lyc_nanovllm.user.user_talk
def main():
    path = "/home/wind12335/workspace/nano-vllm-learning/models"   # ★绝对路径：expanduser 只展开~，相对路径换目录就丢
    tokenizer = AutoTokenizer.from_pretrained(path)

    # 运行 默认eager模式
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)
    sampling_params = SamplingParams(temperature=0.6, max_tokens=256) # "这条请求最多生成 256 个新 token

    
    is_user : bool = True
    if is_user :
        raw = input("你要问什么：")
        prompts = [tokenizer.apply_chat_template(           # ★套模板
                        [{"role": "user", "content": raw}],
                        tokenize=False,                     # 返回字符串（拼好的对话文本），不是 ids
                        add_generation_prompt=True)]        # ★结尾补上"该助手开口了"——生成从这里起跑
        outputs = llm.generate(prompts, sampling_params)
    else:
        prompts = [
                    "用中文介绍北京",
                    "计算120 + 4.5 * 20，给出解题过程",
                ]
        
        prompts=[
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for prompt in prompts
        ]
        outputs = llm.generate(prompts,sampling_params)

    for prompt, output in zip(prompts, outputs):
            print("\n")
            print("\n")
            print(f"Prompt用户输入: {prompt!r}")
            print(f"Completion回答: {output['text']!r}")


if __name__ == "__main__":
    main()