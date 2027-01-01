import torch
import torchaudio
from datasets import Dataset, load_dataset
from tqdm import tqdm
from datasets.arrow_writer import ArrowWriter
import argparse

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from amphion_utils import amphion_codec
from config import ModelConfig
codec = amphion_codec(
    ModelConfig(infer_ckpt_dir=str(PROJECT_ROOT / "pretrained")),
    device="cuda",
)

from text.phonemize import phonemize
from text import cleaned_text_to_sequence


class AudioResampler:
    def __init__(self, target_sr=24000):
        self.target_sr = target_sr
        self.resamplers = {}

    def __call__(self, wav, sr):
        if sr == self.target_sr:
            return wav

        if sr not in self.resamplers:
            self.resamplers[sr] = torchaudio.transforms.Resample(
                orig_freq=sr,
                new_freq=self.target_sr
            ).to("cuda")

        return self.resamplers[sr](wav)
    
from collections import defaultdict
def repetition_found(text, length=2, tolerance=10):
    pattern_count = defaultdict(int)
    for i in range(len(text) - length + 1):
        pattern = text[i : i + length]
        pattern_count[pattern] += 1
    for pattern, count in pattern_count.items():
        if count > tolerance:
            return True
    return False

out_zh = {
    "ZH_B00041_S06226",
    "ZH_B00042_S09204",
    "ZH_B00065_S09430",
    "ZH_B00065_S09431",
    "ZH_B00066_S09327",
    "ZH_B00066_S09328",
}
zh_filters = ["い", "て"]
# seems synthesized audios, or heavily code-switched
out_en = {
    "EN_B00013_S00913",
    "EN_B00042_S00120",
    "EN_B00055_S04111",
    "EN_B00061_S00693",
    "EN_B00061_S01494",
    "EN_B00061_S03375",
    "EN_B00059_S00092",
    "EN_B00111_S04300",
    "EN_B00100_S03759",
    "EN_B00087_S03811",
    "EN_B00059_S00950",
    "EN_B00089_S00946",
    "EN_B00078_S05127",
    "EN_B00070_S04089",
    "EN_B00074_S09659",
    "EN_B00061_S06983",
    "EN_B00061_S07060",
    "EN_B00059_S08397",
    "EN_B00082_S06192",
    "EN_B00091_S01238",
    "EN_B00089_S07349",
    "EN_B00070_S04343",
    "EN_B00061_S02400",
    "EN_B00076_S01262",
    "EN_B00068_S06467",
    "EN_B00076_S02943",
    "EN_B00064_S05954",
    "EN_B00061_S05386",
    "EN_B00066_S06544",
    "EN_B00076_S06944",
    "EN_B00072_S08620",
    "EN_B00076_S07135",
    "EN_B00076_S09127",
    "EN_B00065_S00497",
    "EN_B00059_S06227",
    "EN_B00063_S02859",
    "EN_B00075_S01547",
    "EN_B00061_S08286",
    "EN_B00079_S02901",
    "EN_B00092_S03643",
    "EN_B00096_S08653",
    "EN_B00063_S04297",
    "EN_B00063_S04614",
    "EN_B00079_S04698",
    "EN_B00104_S01666",
    "EN_B00061_S09504",
    "EN_B00061_S09694",
    "EN_B00065_S05444",
    "EN_B00063_S06860",
    "EN_B00065_S05725",
    "EN_B00069_S07628",
    "EN_B00083_S03875",
    "EN_B00071_S07665",
    "EN_B00071_S07665",
    "EN_B00062_S04187",
    "EN_B00065_S09873",
    "EN_B00065_S09922",
    "EN_B00084_S02463",
    "EN_B00067_S05066",
    "EN_B00106_S08060",
    "EN_B00073_S06399",
    "EN_B00073_S09236",
    "EN_B00087_S00432",
    "EN_B00085_S05618",
    "EN_B00064_S01262",
    "EN_B00072_S01739",
    "EN_B00059_S03913",
    "EN_B00069_S04036",
    "EN_B00067_S05623",
    "EN_B00060_S05389",
    "EN_B00060_S07290",
    "EN_B00062_S08995",
}
en_filters = ["ا", "い", "て"]


def main(args):
    language = args.language
    path = f"Emilia/{str.upper(language)}/*.tar"
    # dataset = load_dataset(
    #     "amphion/Emilia-Dataset", 
    #     data_files={language:path},
    #     split=language, 
    #     cache_dir="/work/gj18/e43018/.cache/huggingface/datasets")
    dataset = load_dataset(
        "amphion/Emilia-Dataset",
        data_files={language: path},
        split=language,
        cache_dir="/mnt/e/yd/github/GibbsTTS/preprocess",
        streaming=True,
    )
    dataset = list(dataset.take(100))

    # zh: 19969297
    # en: 18136271

    target_sr=24000
    resampler = AudioResampler(target_sr)

    start_id = args.id * args.size
    end_id = (args.id+1) * args.size
    with ArrowWriter(path=args.arrow_path) as writer:
        for i in tqdm(range(start_id, end_id)):
            data = dataset[i]
            array = data['mp3']['array']
            sr = data['mp3']['sampling_rate']
            text = data['json']['text']
            filename = data['json']['id']
            wav_path = data["json"]["wav"]

            if language == "en":
                if (
                    wav_path.split("/")[1] in out_en
                    or any(f in text for f in en_filters)
                    or repetition_found(text, length=4)
                ):
                    continue
            if language == "zh":
                if (
                    wav_path.split("/")[1] in out_zh 
                    or any(f in text for f in zh_filters) 
                    or repetition_found(text)):
                        continue
                else:
                    text = text.translate(
                        str.maketrans({",": "，", "!": "！", "?": "？"})
                    )  # not "。" cuz much code-switched

            try:
                phone, language = phonemize(text)
                phone = cleaned_text_to_sequence(phone)
            except:
                continue
            if language is None:
                continue
        
            wav = torch.from_numpy(array).float().to("cuda")
            if sr != target_sr:
                wav = resampler(wav, sr)
            with torch.no_grad():
                codes = codec.encode(wav[None, None, :]).squeeze(0)
            length = codes.shape[0]
            
            if len(phone) >= length:
                continue

            line = {"id": filename, "language": language, "text": text, "phone": phone, "token": codes, "token_length": length}
            writer.write(line)
        writer.finalize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", type=str, required=True)
    parser.add_argument("--arrow_path", type=str, required=True)
    parser.add_argument("--id", type=int, required=True)
    parser.add_argument("--size", type=int, default=300000, required=False)
    
    args = parser.parse_args()
    main(args)