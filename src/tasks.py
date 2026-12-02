from .templates import *
from .utils import temp_seed
import json
import os
from datasets import load_dataset
from dataclasses import dataclass
from typing import List, Union
import string
import random
import datasets
import sys
import numpy as np
import logging

logger = logging.getLogger(__name__)

_REPO_DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def _resolve_data_dir(default_subpath):
    """Return the directory each task should load from.

    Honors env var MOE_DATA_DIR (set from run_dpaggzo.py's --data_dir).
    Otherwise falls back to <repo>/data/<default_subpath>. The user is
    responsible for pointing --data_dir at a directory appropriate for
    the task being run.
    """
    env = os.environ.get("MOE_DATA_DIR")
    if env:
        return env
    return os.path.join(_REPO_DATA_ROOT, default_subpath)


logger.setLevel(logging.INFO)


def get_task(task_name):
    aa = task_name.split("__")
    if len(aa) == 2:
        task_group, subtask = aa
    else:
        task_group = aa[0]
        subtask = None
    class_ = getattr(sys.modules[__name__], f"{task_group}Dataset")
    instance = class_(subtask)
    return instance


@dataclass
class Sample:
    id: int = None
    data: dict = None
    correct_candidate: Union[str, List[str]] = None
    candidates: List[str] = None


class Dataset:
    mixed_set = False
    train_sep = "\n\n"
    generation = False # whether this is a generation task

    def __init__(self, subtask=None, **kwargs) -> None:
        self.subtask = subtask
    
    def get_task_name(self):
        return self.subtask
        
    def load_dataset():
        raise NotImplementedError
    
    def get_template(self, template_version=0):
       templates = {0: Template}
       return templates[template_version]
   
    def build_sample(self, example):
        return 
     
    def sample_train_sets(self, num_train=32, num_dev=None, num_eval=None, num_train_sets=None, seed=None):
        if seed is not None:
            # one train/demo set using the designated seed
            seeds = [seed]
        elif num_train_sets is not None:
            # num_train_sets train/demo sets
            seeds = list(range(num_train_sets))
        else: 
            # one train/demo set per evaluation sample
            assert num_dev is None # not supported
            len_valid_samples = len(self.samples["valid"]) if num_eval is None else num_eval
            with temp_seed(0):
                seeds = np.random.randint(0, 10000, len_valid_samples)

        train_samples = [] 
        for i, set_seed in enumerate(seeds):
            if self.mixed_set:
                raise NotImplementedError
                train_samples.append(self.sample_subset(data_split="valid", seed=set_seed, num=num_train, exclude=i))
            else:
                if num_dev is not None:
                    train_samples.append(self.sample_subset(data_split="train", seed=set_seed, num=num_train+num_dev)) # dev set is included at the end of train set
                    if num_train + num_dev > len(self.samples["train"]):
                        logger.warn("num_train + num_dev > available training examples")
                else:
                    train_samples.append(self.sample_subset(data_split="train", seed=set_seed, num=num_train))
                if num_dev is not None:
                    logger.info(f"Sample train set {len(train_samples[-1])}/{len(self.samples['train'])}")
                    logger.info(f"... including dev set {num_dev} samples")
        return train_samples

    def sample_subset(self, data_split="train", seed=0, num=100, exclude=None):
        with temp_seed(seed):
            samples = self.samples[data_split] 
            lens = len(samples)
            index = np.random.permutation(lens).tolist()[:num if exclude is None else num+1]
            if exclude is not None and exclude in index:
                index.remove(exclude)
            else:
                index = index[:num]
            return [samples[i] for i in index]
    
    @property
    def valid_samples(self):
        return self.samples["valid"]


class SST2Dataset(Dataset):
    train_sep = "\n\n"

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path, **kwargs):
        d = load_dataset('glue', 'sst2')
        train_d = d["train"]
        validation_d = d["validation"]

        train_samples = [self.build_sample(example) for example in train_d]
        valid_samples = [self.build_sample(example) for example in validation_d]

        self.samples = {"train": train_samples, "valid": valid_samples}

    def build_sample(self, example):
        label = int(example["label"])
        return Sample(id=example["idx"], data=example, correct_candidate=label, candidates=[0, 1])

    def get_template(self, template_version=0):
        return {0: SST2Template}[template_version]()
        
    
class CopaDataset(Dataset):
    train_sep = "\n\n"
    mixed_set = False

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)
        
    def load_dataset(self, path, **kwargs):
        train_examples = load_dataset('super_glue', "copa")["train"]
        valid_examples = load_dataset('super_glue', "copa")["validation"]
    
        train_samples = [self.build_sample(example) for example in train_examples]
        valid_samples = [self.build_sample(example) for example in valid_examples]
        self.samples = {"train": train_samples, "valid": valid_samples}
    
    # for generative tasks, candidates are []
    def build_sample(self, example):
        sample = \
            Sample(
                id=example["idx"],
                data=example,
                candidates=[example["choice1"], example["choice2"]],
                correct_candidate=example[f"choice{example['label'] + 1}"],
            )
        
        return sample
        
    def get_template(self, template_version=0):
        return {0: CopaTemplate}[template_version]()


class BoolQDataset(Dataset):
    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)
    
    def load_dataset(self, path, **kwargs):
        d = load_dataset("boolq")
        train_set = d["train"]
        valid_set = d["validation"]

        train_samples = [self.build_sample(example) for example in train_set]
        valid_samples = [self.build_sample(example) for example in valid_set]
        self.samples = {"train": train_samples, "valid": valid_samples}
    
    def build_sample(self, example):
        sample = \
            Sample(
                data=example,
                candidates=["Yes", "No"],
                correct_candidate="Yes" if example["answer"] else "No",
            )
        
        return sample
    
    def get_template(self, template_version=2):
        return {0: BoolQTemplate, 1: BoolQTemplateV2, 2: BoolQTemplateV3}[template_version]()


class MultiRCDataset(Dataset):
    
    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)
    
    def load_dataset(self, path, **kwargs):
        d = load_dataset("super_glue", "multirc")
        train_set = d["train"]
        valid_set = d["validation"]

        train_samples = [self.build_sample(example) for example in train_set]
        valid_samples = [self.build_sample(example) for example in valid_set]
        self.samples = {"train": train_samples, "valid": valid_samples}
    
    def build_sample(self, example):
        sample = \
            Sample(
                data=example,
                candidates=[0, 1],
                correct_candidate=example['label']
            )
        
        return sample
    
    def get_template(self, template_version=0):
        return {0: MultiRCTemplate}[template_version]()


class CBDataset(Dataset):
    
    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)
    
    def load_dataset(self, path, **kwargs):
        d = load_dataset("super_glue", "cb")
        train_set = d["train"]
        valid_set = d["validation"]

        train_samples = [self.build_sample(example) for example in train_set]
        valid_samples = [self.build_sample(example) for example in valid_set]
        self.samples = {"train": train_samples, "valid": valid_samples}
    
    def build_sample(self, example):
        sample = \
            Sample(
                data=example,
                candidates=[0, 1, 2],
                correct_candidate=example['label']
            )
        
        return sample
    
    def get_template(self, template_version=0):
        return {0: CBTemplate}[template_version]()


class WICDataset(Dataset):
    
    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)
    
    def load_dataset(self, path, **kwargs):
        d = load_dataset("super_glue", "wic")
        train_set = d["train"]
        valid_set = d["validation"]

        train_samples = [self.build_sample(example) for example in train_set]
        valid_samples = [self.build_sample(example) for example in valid_set]
        self.samples = {"train": train_samples, "valid": valid_samples}
    
    def build_sample(self, example):
        sample = \
            Sample(
                data=example,
                candidates=[0, 1],
                correct_candidate=example['label']
            )
        
        return sample
    
    def get_template(self, template_version=0):
        return {0: WICTemplate}[template_version]()


class WSCDataset(Dataset):
    
    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)
    
    def load_dataset(self, path, **kwargs):
        d = load_dataset("super_glue", "wsc.fixed")
        train_set = d["train"]
        valid_set = d["validation"]

        train_samples = [self.build_sample(example) for example in train_set]
        valid_samples = [self.build_sample(example) for example in valid_set]
        self.samples = {"train": train_samples, "valid": valid_samples}
    
    def build_sample(self, example):
        sample = \
            Sample(
                data=example,
                candidates=[0, 1],
                correct_candidate=example['label']
            )
        
        return sample
    
    def get_template(self, template_version=0):
        return {0: WSCTemplate}[template_version]()


class ReCoRDDataset(Dataset):
    
    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)
    
    def load_dataset(self, path, **kwargs):
        d = load_dataset("super_glue", "record")
        train_set = d["train"]
        valid_set = d["validation"]

        train_samples = [self.build_sample(example) for example in train_set]
        valid_samples = [self.build_sample(example) for example in valid_set]
        self.samples = {"train": train_samples, "valid": valid_samples}
    
    def build_sample(self, example):
        sample = \
            Sample(
                data=example,
                candidates=example['entities'],
                correct_candidate=example['answers']
            )
        
        return sample
    
    def get_template(self, template_version=0):
        return {0: ReCoRDTemplateGPT3}[template_version]()


class RTEDataset(Dataset):
    
    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)
    
    def load_dataset(self, path, **kwargs):
        d = load_dataset("super_glue", "rte")
        train_set = d["train"]
        valid_set = d["validation"]

        train_samples = [self.build_sample(example) for example in train_set]
        valid_samples = [self.build_sample(example) for example in valid_set]
        self.samples = {"train": train_samples, "valid": valid_samples}
    
    def build_sample(self, example):
        sample = \
            Sample(
                data=example,
                candidates=[0, 1],
                correct_candidate=example['label']
            )
        
        return sample
    
    def get_template(self, template_version=0):
        return {0: RTETemplate}[template_version]()

 
class SQuADDataset(Dataset):
    metric_name = "f1"
    generation = True

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset()
        
    def load_dataset(self):
        dataset = load_dataset("squad")
        train_examples = dataset["train"]
        valid_examples = dataset["validation"]

        train_samples = [self.build_sample(example, idx) for idx, example in enumerate(train_examples)]
        valid_samples = [self.build_sample(example, idx) for idx, example in enumerate(valid_examples)]
        self.samples = {"train": train_samples, "valid": valid_samples}
    
    # for generative tasks, candidates are []
    def build_sample(self, example, idx):
        answers = example['answers']['text']
        assert len(answers) > 0
        return Sample(
            id=idx,
            data={
                "title": example['title'],
                "context": example['context'],
                "question": example['question'],
                "answers": answers
            },
            candidates=None,
            correct_candidate=answers
        )
        
    def get_template(self, template_version=0):
        return {0: SQuADv2Template}[template_version]()


class DROPDataset(Dataset):
    metric_name = "f1"
    generation = True

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset()

    def load_dataset(self):
        dataset = load_dataset("drop")
        train_examples = dataset["train"]
        valid_examples = dataset["validation"]

        train_samples = [self.build_sample(example, idx) for idx, example in enumerate(train_examples)]
        valid_samples = [self.build_sample(example, idx) for idx, example in enumerate(valid_examples)]
        self.samples = {"train": train_samples, "valid": valid_samples}

    # for generative tasks, candidates are []
    def build_sample(self, example, idx):
        answers = example['answers_spans']['spans']
        assert len(answers) > 0
        return Sample(
            id=idx,
            data={
                "context": example['passage'],
                "question": example['question'],
                "answers": answers
            },
            candidates=None,
            correct_candidate=answers
        )

    def get_template(self, template_version=0):
        return {0: DROPTemplate}[template_version]()


# ─────────────────────────────────────────────────────────────────────────────
# SST-5  (Stanford Sentiment Treebank, 5 classes)
# Loaded from local stsa.fine.{train,dev,test} files.
# File format: "<label> <text>" where label ∈ {0,1,2,3,4}.
# ─────────────────────────────────────────────────────────────────────────────
class SST5Dataset(Dataset):
    train_sep = "\n\n"

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path=None, **kwargs):
        data_dir = _resolve_data_dir("original/sst-5")
        train_samples = self._load_stsa(os.path.join(data_dir, "stsa.fine.train"))
        valid_samples = self._load_stsa(os.path.join(data_dir, "stsa.fine.dev"))
        self.samples = {"train": train_samples, "valid": valid_samples}

    def _load_stsa(self, filepath):
        samples = []
        with open(filepath, encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                label = int(line[0])
                text  = line[2:].strip()   # skip "N " prefix
                samples.append(Sample(
                    id=idx,
                    data={"sentence": text},
                    correct_candidate=label,
                    candidates=[0, 1, 2, 3, 4],
                ))
        return samples

    def get_template(self, template_version=0):
        return {0: SST5Template}[template_version]()


class MNLIDataset(Dataset):
    train_sep = "\n\n"

    def __init__(self, subtask="matched", **kwargs) -> None:
        """
        subtask:
          - "matched" / "mismatched" / "both"
        """
        self.load_dataset(subtask=subtask, **kwargs)

    @staticmethod
    def _map_label(label):
        if label is None:
            return None
        if isinstance(label, int):
            return label if label in [0, 1, 2] else None
        if isinstance(label, str):
            if label == "":
                return None
            mapping = {"entailment": 0, "neutral": 1, "contradiction": 2}
            return mapping.get(label, None)
        try:
            label = int(label)
            return label if label in [0, 1, 2] else None
        except Exception:
            return None

    def load_dataset(self, subtask="matched", **kwargs):
        if subtask is None:
            subtask = "matched"
        _data_dir = _resolve_data_dir("original/MNLI/huggface")
        data_files = {
            "train":                  os.path.join(_data_dir, "train-00000-of-00001.parquet"),
            "validation_matched":     os.path.join(_data_dir, "validation_matched-00000-of-00001.parquet"),
            "validation_mismatched":  os.path.join(_data_dir, "validation_mismatched-00000-of-00001.parquet"),
        }
        d = load_dataset("parquet", data_files=data_files)

        train_d = d["train"]
        train_samples = [s for s in (self.build_sample(ex) for ex in train_d) if s is not None]
        valid_samples = [self.build_sample(ex) for ex in d["validation_matched"]]
        self.samples = {"train": train_samples, "valid": valid_samples}

    def build_sample(self, example):
        premise = example.get("premise", None) or example.get("sentence1", None)
        hypothesis = example.get("hypothesis", None) or example.get("sentence2", None)
        if premise is None or hypothesis is None:
            return None

        label = self._map_label(example.get("label", None))
        if label is None:
            return None

        ex_id = example.get("idx", None)
        if ex_id is None:
            ex_id = example.get("id", None)
        if ex_id is None:
            ex_id = -1

        return Sample(
            id=ex_id,
            data=example,
            correct_candidate=label,
            candidates=[0, 1, 2],
        )

    def get_template(self, template_version=0):
        return {0: MNLITemplate}[template_version]()


# ─────────────────────────────────────────────────────────────────────────────
# QQP  (Quora Question Pairs, binary duplicate detection)
# Loaded via HuggingFace glue/qqp.
# Labels: 0=not_duplicate  1=duplicate
# Primary metric: binary F1 (positive class = 1, i.e. "duplicate").
# ─────────────────────────────────────────────────────────────────────────────
class QQPDataset(Dataset):
    train_sep = "\n\n"
    metric_names = ["f1_binary", "accuracy"]   # primary first; used for sorting / best-model selection

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path=None, **kwargs):
        d = load_dataset("glue", "qqp")
        train_samples = [self.build_sample(ex) for ex in d["train"]]
        valid_samples = [self.build_sample(ex) for ex in d["validation"]]
        self.samples = {"train": train_samples, "valid": valid_samples}

    def build_sample(self, example):
        label = int(example["label"])
        return Sample(
            id=example["idx"],
            data=example,
            correct_candidate=label,
            candidates=[0, 1],
        )

    def get_template(self, template_version=0):
        return {0: QQPTemplate}[template_version]()


class QNLIDataset(Dataset):
    train_sep = "\n\n"

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path=None, **kwargs):
        d = load_dataset("glue", "qnli")
        train_samples = [self.build_sample(ex) for ex in d["train"]]
        valid_samples = [self.build_sample(ex) for ex in d["validation"]]
        self.samples = {"train": train_samples, "valid": valid_samples}

    def build_sample(self, example):
        label = int(example["label"])
        return Sample(
            id=example["idx"],
            data=example,
            correct_candidate=label,
            candidates=[0, 1],
        )

    def get_template(self, template_version=0):
        return {0: QNLITemplate}[template_version]()
