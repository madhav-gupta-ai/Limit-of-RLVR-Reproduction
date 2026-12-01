#!/bin/bash
# ./setup.sh                 fetch the authors' code at the commit we used and apply our edits (EDITS.md).
#                            Enough for the CPU analysis scripts, together with `pip install -r requirements.txt`.
# ./setup.sh gpu [model...]  also build the sampling env in env/ (Linux, CUDA 12.4, Python 3.10) and download the
#                            listed models into models/ (all five if none are given, ~15 GB each).
set -e
cd "$(dirname "$0")"
UPSTREAM_COMMIT=79c348f4543330bb78b01a5332df09fea2700f70
if [ ! -d limit-of-RLVR ]; then
  git clone -q --filter=blob:none https://github.com/LeapLabTHU/limit-of-RLVR.git limit-of-RLVR
  git -C limit-of-RLVR checkout -q $UPSTREAM_COMMIT
  git -C limit-of-RLVR apply ../patches/limit-of-RLVR.patch
fi
[ "$1" = gpu ] || exit 0
shift

export UV_CACHE_DIR=${UV_CACHE_DIR:-$PWD/.cache/uv} HF_HOME=${HF_HOME:-$PWD/.cache/huggingface}
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
[ -d env ] || uv venv env --python 3.10
source env/bin/activate
uv pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install "vllm==0.6.3" "transformers<4.48" setuptools pip
(cd limit-of-RLVR/math && uv pip install -e . torch==2.4.0 vllm==0.6.3)   # without the pins uv swaps in a newer torch and an old vllm
uv pip install "pyarrow<15" wandb matplotlib pandas      # datasets 2.14 (pulled by the repo) crashes on pyarrow >= 15
mkdir -p models
for m in ${@:-Qwen2.5-7B Qwen-2.5-7B-SimpleRL-Zoo Qwen2.5-Math-7B Qwen2.5-Math-7B-Oat-Zero DeepSeek-R1-Distill-Qwen-7B}; do
  case $m in
    Qwen2.5-7B)                  hf=Qwen/Qwen2.5-7B ;;
    Qwen-2.5-7B-SimpleRL-Zoo)    hf=hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo ;;
    Qwen2.5-Math-7B)             hf=Qwen/Qwen2.5-Math-7B ;;
    Qwen2.5-Math-7B-Oat-Zero)    hf=sail/Qwen2.5-Math-7B-Oat-Zero ;;
    DeepSeek-R1-Distill-Qwen-7B) hf=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B ;;
    *) echo "unknown model $m"; exit 1 ;;
  esac
  [ -f models/$m/config.json ] || huggingface-cli download $hf --local-dir models/$m
done
