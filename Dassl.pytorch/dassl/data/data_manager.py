import torch
import torchvision.transforms as T
from tabulate import tabulate
from torch.utils.data import Dataset as TorchDataset
import clip
from dassl.utils import read_image

from .datasets import build_dataset
from .samplers import build_sampler
from .transforms import INTERPOLATION_MODES, build_transform
import json
from templates.imagenet_templates import IMAGENET_TEMPLATES
from templates.mapper_data import ctx_templates
import random
import numpy as np


def worker_init_fn(worker_id):
    """
    Initialize worker processes with deterministic seeds.
    This ensures DataLoader workers produce reproducible data augmentation.
    """
                                             
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_data_loader(
        cfg,
        sampler_type="SequentialSampler",
        data_source=None,
        batch_size=64,
        n_domain=0,
        n_ins=2,
        tfm=None,
        is_train=True,
        dataset_wrapper=None,
        class_names=None
):
                                                 
    use_image_supervised = (
        cfg.TRAINER.NAME == "FGPT"
        and cfg.TRAINER.FGPT.get("W_VTI", 0.0) > 0.0
    )

                                         
    if is_train and cfg.TRAINER.NAME == "FGPT":
        if use_image_supervised:
            data_source = DatasetWrapper_Joint(cfg, class_names, data_source, tfm)
        else:
            data_source = DatasetWrapper_TextOnly(cfg, class_names)
                   
    sampler = build_sampler(
        sampler_type,
        cfg=cfg,
        data_source=data_source,
        batch_size=batch_size,
        n_domain=n_domain,
        n_ins=n_ins
    )

    if dataset_wrapper is None:
        dataset_wrapper = DatasetWrapper

    if is_train and cfg.TRAINER.NAME == "FGPT":
                                                    
        data_loader = torch.utils.data.DataLoader(
            data_source,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=cfg.DATALOADER.NUM_WORKERS,
            drop_last=is_train and len(data_source) >= batch_size,
            pin_memory=(torch.cuda.is_available() and cfg.USE_CUDA),
            worker_init_fn=worker_init_fn                                        
        )
    else:
                                                   
        data_loader = torch.utils.data.DataLoader(
            dataset_wrapper(cfg, data_source, transform=tfm, is_train=is_train),
            batch_size=batch_size,
            sampler=sampler,
            num_workers=cfg.DATALOADER.NUM_WORKERS,
            drop_last=is_train and len(data_source) >= batch_size,
            pin_memory=(torch.cuda.is_available() and cfg.USE_CUDA),
            worker_init_fn=worker_init_fn                                        
        )
    assert len(data_loader) > 0

    return data_loader


class DataManager:

    def __init__(
            self,
            cfg,
            custom_tfm_train=None,
            custom_tfm_test=None,
            dataset_wrapper=None
    ):
                      
        dataset = build_dataset(cfg)

                         
        if custom_tfm_train is None:
            tfm_train = build_transform(cfg, is_train=True)
        else:
            print("* Using custom transform for training")
            tfm_train = custom_tfm_train

        if custom_tfm_test is None:
            tfm_test = build_transform(cfg, is_train=False)
        else:
            print("* Using custom transform for testing")
            tfm_test = custom_tfm_test

                              
        train_loader_x = build_data_loader(
            cfg,
            sampler_type=cfg.DATALOADER.TRAIN_X.SAMPLER,
            data_source=dataset.train_x,
            batch_size=cfg.DATALOADER.TRAIN_X.BATCH_SIZE,
            n_domain=cfg.DATALOADER.TRAIN_X.N_DOMAIN,
            n_ins=cfg.DATALOADER.TRAIN_X.N_INS,
            tfm=tfm_train,
            is_train=True,
            dataset_wrapper=dataset_wrapper,
            class_names=dataset.classnames
        )

                              
        train_loader_u = None
        if dataset.train_u:
            sampler_type_ = cfg.DATALOADER.TRAIN_U.SAMPLER
            batch_size_ = cfg.DATALOADER.TRAIN_U.BATCH_SIZE
            n_domain_ = cfg.DATALOADER.TRAIN_U.N_DOMAIN
            n_ins_ = cfg.DATALOADER.TRAIN_U.N_INS

            if cfg.DATALOADER.TRAIN_U.SAME_AS_X:
                sampler_type_ = cfg.DATALOADER.TRAIN_X.SAMPLER
                batch_size_ = cfg.DATALOADER.TRAIN_X.BATCH_SIZE
                n_domain_ = cfg.DATALOADER.TRAIN_X.N_DOMAIN
                n_ins_ = cfg.DATALOADER.TRAIN_X.N_INS

            train_loader_u = build_data_loader(
                cfg,
                sampler_type=sampler_type_,
                data_source=dataset.train_u,
                batch_size=batch_size_,
                n_domain=n_domain_,
                n_ins=n_ins_,
                tfm=tfm_train,
                is_train=True,
                dataset_wrapper=dataset_wrapper
            )

                          
        val_loader = None
        if dataset.val:
            val_loader = build_data_loader(
                cfg,
                sampler_type=cfg.DATALOADER.TEST.SAMPLER,
                data_source=dataset.val,
                batch_size=cfg.DATALOADER.TEST.BATCH_SIZE,
                tfm=tfm_test,
                is_train=False,
                dataset_wrapper=dataset_wrapper
            )

                           
        test_loader = build_data_loader(
            cfg,
            sampler_type=cfg.DATALOADER.TEST.SAMPLER,
            data_source=dataset.test,
            batch_size=cfg.DATALOADER.TEST.BATCH_SIZE,
            tfm=tfm_test,
            is_train=False,
            dataset_wrapper=dataset_wrapper
        )

                    
        self._num_classes = dataset.num_classes
        self._num_source_domains = len(cfg.DATASET.SOURCE_DOMAINS)
        self._lab2cname = dataset.lab2cname

                                  
        self.dataset = dataset
        self.train_loader_x = train_loader_x
        self.train_loader_u = train_loader_u
        self.val_loader = val_loader
        self.test_loader = test_loader

        if cfg.VERBOSE:
            self.show_dataset_summary(cfg)

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def num_source_domains(self):
        return self._num_source_domains

    @property
    def lab2cname(self):
        return self._lab2cname

    def show_dataset_summary(self, cfg):
        dataset_name = cfg.DATASET.NAME
        source_domains = cfg.DATASET.SOURCE_DOMAINS
        target_domains = cfg.DATASET.TARGET_DOMAINS

        table = []
        table.append(["Dataset", dataset_name])
        if source_domains:
            table.append(["Source", source_domains])
        if target_domains:
            table.append(["Target", target_domains])
        table.append(["# classes", f"{self.num_classes:,}"])
        table.append(["# train_x", f"{len(self.dataset.train_x):,}"])
        if self.dataset.train_u:
            table.append(["# train_u", f"{len(self.dataset.train_u):,}"])
        if self.dataset.val:
            table.append(["# val", f"{len(self.dataset.val):,}"])
        table.append(["# test", f"{len(self.dataset.test):,}"])

        print(tabulate(table))


class DatasetWrapper(TorchDataset):

    def __init__(self, cfg, data_source, transform=None, is_train=False):
        self.cfg = cfg
        self.data_source = data_source
        self.transform = transform                                
        self.is_train = is_train
                                                                       
        self.k_tfm = cfg.DATALOADER.K_TRANSFORMS if is_train else 1
        self.return_img0 = cfg.DATALOADER.RETURN_IMG0

        if self.k_tfm > 1 and transform is None:
            raise ValueError(
                "Cannot augment the image {} times "
                "because transform is None".format(self.k_tfm)
            )

                                                                  
        interp_mode = INTERPOLATION_MODES[cfg.INPUT.INTERPOLATION]
        to_tensor = []
        to_tensor += [T.Resize(cfg.INPUT.SIZE, interpolation=interp_mode)]
        to_tensor += [T.ToTensor()]
        if "normalize" in cfg.INPUT.TRANSFORMS:
            normalize = T.Normalize(
                mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD
            )
            to_tensor += [normalize]
        self.to_tensor = T.Compose(to_tensor)

    def __len__(self):
        return len(self.data_source)

    def __getitem__(self, idx):
        item = self.data_source[idx]

        output = {
            "label": item.label,
            "domain": item.domain,
            "impath": item.impath,
            "index": idx
        }

        img0 = read_image(item.impath)

        if self.transform is not None:
            if isinstance(self.transform, (list, tuple)):
                for i, tfm in enumerate(self.transform):
                    img = self._transform_image(tfm, img0)
                    keyname = "img"
                    if (i + 1) > 1:
                        keyname += str(i + 1)
                    output[keyname] = img
            else:
                img = self._transform_image(self.transform, img0)
                output["img"] = img
        else:
            output["img"] = img0

        if self.return_img0:
            output["img0"] = self.to_tensor(img0)                            

        return output

    def _transform_image(self, tfm, img0):
        img_list = []

        for k in range(self.k_tfm):
            img_list.append(tfm(img0))

        img = img_list
        if len(img) == 1:
            img = img[0]

        return img


class DatasetWrapper_TextOnly(TorchDataset):

    def __init__(self, cfg, class_names):
        self.cfg = cfg
        self.class_names = class_names

        name_to_id = {}
        for class_id, class_name in enumerate(self.class_names):
            name_to_id[class_name.lower().replace("_", " ")] = class_id

               
                                                                       
                                                                              
        self.prompt_input_texts = []
        self.target_texts = []
        self.class_labels = []
        
                                               
        if cfg.TRAINER.NAME == "FGPT":
            n_ctx = cfg.TRAINER.FGPT.N_CTX_TEXT
            use_templates = cfg.TRAINER.FGPT.USE_TEMPLATES
            use_attribute_data = cfg.TRAINER.FGPT.USE_ATTRIBUTE_DATA
            gpt_path = cfg.TRAINER.FGPT.GPT_PATH
        else:
            n_ctx = cfg.TRAINER.PROTEXT.N_CTX_TEXT
            use_templates = cfg.TRAINER.PROTEXT.USE_TEMPLATES
            use_attribute_data = cfg.TRAINER.PROTEXT.USE_ATTRIBUTE_DATA
            gpt_path = cfg.TRAINER.PROTEXT.GPT_PATH

                                                           
                                           
                                                      
                                                           
        if use_templates:
            print("Using standard 80 templates for data creation")
            for class_name in self.class_names:
                class_name_clean = class_name.replace("_", " ")
                all_templates = [t.format(class_name_clean) for t in IMAGENET_TEMPLATES]

                                                
                richer_texts = all_templates[1:]

                                                                           
                if n_ctx <= 4:
                    base_prompt_text = all_templates[0]                              
                else:
                    prompt_prefix = " ".join(["X"] * n_ctx)
                    base_prompt_text = f"{prompt_prefix} {class_name_clean}."

                prompt_inputs = [base_prompt_text] * len(richer_texts)
                labels = [name_to_id[class_name.lower().replace('_', ' ')]] * len(richer_texts)

                self.prompt_input_texts += prompt_inputs
                self.target_texts += richer_texts
                self.class_labels += labels

                                                           
                                  
                                                              
                                                           
        if use_attribute_data:
            print("Using 46 attribute prompt templates for data creation")
            for class_name in self.class_names:
                class_name_clean = class_name.replace("_", " ")
                all_attr_texts = [t.format(class_name_clean) for t in ctx_templates]

                richer_texts = all_attr_texts[1:]

                if n_ctx <= 4:
                    base_prompt_text = all_attr_texts[0]
                else:
                    prompt_prefix = " ".join(["X"] * n_ctx)
                    base_prompt_text = f"{prompt_prefix} {class_name_clean}."

                prompt_inputs = [base_prompt_text] * len(richer_texts)
                labels = [name_to_id[class_name.lower().replace('_', ' ')]] * len(richer_texts)

                self.prompt_input_texts += prompt_inputs
                self.target_texts += richer_texts
                self.class_labels += labels

                                                           
                                   
                                                        
                                                           
        if gpt_path != "":
            with open(gpt_path, "r") as f:
                gpt_prompt_dict = json.load(f)

            used_classes = 0
            for raw_key, gpt_descriptions in gpt_prompt_dict.items():
                class_name_clean = raw_key.replace("_", " ").lower()

                if class_name_clean not in name_to_id:
                    continue

                if n_ctx <= 4:
                    base_prompt_text = f"a photo of a {class_name_clean}."
                else:
                    prompt_prefix = " ".join(["X"] * n_ctx)
                    base_prompt_text = f"{prompt_prefix} {class_name_clean}."

                prompt_inputs = [base_prompt_text] * len(gpt_descriptions)
                labels = [name_to_id[class_name_clean]] * len(gpt_descriptions)

                self.prompt_input_texts += prompt_inputs
                self.target_texts += gpt_descriptions
                self.class_labels += labels
                used_classes += 1

            print(f"Total classes used from GPT/CuPL dataset: {used_classes}")

        assert len(self.prompt_input_texts) == len(self.target_texts) == len(self.class_labels)
        print(f"Total number of text samples: {len(self.prompt_input_texts)}")

    def __len__(self):
        return len(self.prompt_input_texts)

    def __getitem__(self, idx):
        prompt_input_tokens = clip.tokenize(self.prompt_input_texts[idx])
        target_text_tokens = clip.tokenize(self.target_texts[idx])
        label = self.class_labels[idx]

        return {
            "prompt_input_text": prompt_input_tokens,
            "target_text": target_text_tokens,
            "label": label
        }


class DatasetWrapper_Joint(TorchDataset):
    """
    Joint dataset that returns both text data (for L_cm, L_sa, L_div)
    and image data (for L_vti) in each batch.

    Each sample pairs a text supervision pair with a random image from the same class.
    """

    def __init__(self, cfg, class_names, image_data_source, tfm):
        self.cfg = cfg
        self.class_names = class_names
        self.tfm = tfm

                                                           
        self.text_dataset = DatasetWrapper_TextOnly(cfg, class_names)

                                                                     
        self.image_data_source = image_data_source
        self.class_to_image_indices = {}
        if image_data_source is not None:
            for idx, item in enumerate(image_data_source):
                cid = item.label
                if cid not in self.class_to_image_indices:
                    self.class_to_image_indices[cid] = []
                self.class_to_image_indices[cid].append(idx)

        print(f"[Joint Dataset] Built image index for {len(self.class_to_image_indices)} classes")
        total_images = sum(len(v) for v in self.class_to_image_indices.values())
        print(f"[Joint Dataset] Total images available: {total_images}")

    def __len__(self):
        return len(self.text_dataset)

    def __getitem__(self, idx):
                       
        text_data = self.text_dataset[idx]
        label = text_data["label"]

                                                
        image = torch.zeros(3, 224, 224)                        
        if self.class_to_image_indices and label in self.class_to_image_indices:
            img_idx = random.choice(self.class_to_image_indices[label])
            img_item = self.image_data_source[img_idx]
            img_pil = read_image(img_item.impath)
            if self.tfm is not None:
                image = self.tfm(img_pil)
            else:
                image = self._to_tensor(img_pil)

        return {
            "prompt_input_text": text_data["prompt_input_text"],
            "target_text": text_data["target_text"],
            "label": label,
            "img": image,
        }

    @staticmethod
    def _to_tensor(img_pil):
        """Convert PIL image to tensor without augmentation."""
        import torchvision.transforms.functional as F_t
        return F_t.to_tensor(img_pil)
