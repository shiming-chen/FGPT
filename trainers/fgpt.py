import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.utils import load_pretrained_weights
from dassl.optim import build_optimizer, build_lr_scheduler
from clip import clip

from clip import clip as clip_module
import os.path as osp
from dassl.utils import load_checkpoint
import json


def load_clip_to_cpu_fgpt(cfg, zero_shot_model=False):
       
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip_module._MODELS[backbone_name]
    model_path = clip_module._download(url)

    try:
                             
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    if not zero_shot_model:
                                                                              
                                                                                         
        vision_depth = cfg.TRAINER.FGPT.PROMPT_DEPTH_VISION
        design_details = {"trainer": 'IVLP',
                          "vision_depth": vision_depth,
                          "language_depth": cfg.TRAINER.FGPT.PROMPT_DEPTH_TEXT,
                          "vision_ctx": cfg.TRAINER.FGPT.N_CTX_VISION,
                          "language_ctx": cfg.TRAINER.FGPT.N_CTX_TEXT}
        model = clip_module.build_model(state_dict or model.state_dict(), design_details)
    else:
                                                                      
        design_details = {"trainer": 'IVLP',
                          "vision_depth": 0,
                          "language_depth": 0, "vision_ctx": 0,
                          "language_ctx": 0}
        model = clip_module.build_model(state_dict or model.state_dict(), design_details)
        return model
    return model
from .fgpt_loss import (
    VisionTextInteractionLoss,
    KnowledgeGuidedLoss, 
    RelationalKnowledgeGuidedLoss,
    HSICLoss, 
    FineGrainedContextMappingLoss,
    MarginBasedSemanticAnchoringLoss,
    InterClassPrototypeDiversificationLoss
)
CUSTOM_TEMPLATES_FGPT = {
    "OxfordPets": "a photo of a {}, a type of pet.",
    "OxfordFlowers": "a photo of a {}, a type of flower.",
    "FGVCAircraft": "a photo of a {}, a type of aircraft.",
    "DescribableTextures": "a photo of a {}, a type of a texture.",
    "EuroSAT": "a photo of a centered satellite photo of {}.",
    "StanfordCars": "a photo of a {}.",
    "Food101": "a photo of a {}, a type of food.",
    "SUN397": "a photo of a {}.",
    "Caltech101": "a photo of a {}.",
    "UCF101": "a photo of a {}.",
    "ImageNet": "a photo of a {}.",
    "ImageNetSketch": "a photo of a {}.",
    "ImageNetV2": "a photo of a {}.",
    "ImageNetA": "a photo of a {}.",
    "ImageNetR": "a photo of a {}.",
}


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = self.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        return x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection


class FGPTPromptLearner(nn.Module):
       
    
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
                                       
        assert cfg.TRAINER.FGPT.PROMPT_DEPTH_TEXT >= 1,\
            "In FGPT, Language prompt depth should be >=1"
        n_ctx = cfg.TRAINER.FGPT.N_CTX_TEXT
        ctx_init = cfg.TRAINER.FGPT.CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        assert cfg_imsize == clip_imsize,\
            f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init and n_ctx <= 4:
                                                           
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = n_ctx
            prompt = clip_module.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            if cfg.TRAINER.FGPT.CROSS_DATASET:
                prompt = CUSTOM_TEMPLATES_FGPT[cfg.DATASET.NAME]
            else:
                prompt = "a photo of a {}."
            prompts = [prompt.format(c.replace("_", " ")) for c in classnames]
            prompt_prefix = "a photo of a"
        else:
                                   
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)
            prompts = [prompt_prefix + " " + name.replace("_", " ") + "." for name in classnames]
        print(f"FGPT design")
        print(f'Initial text context: "{prompt_prefix}"')
        print(f"Number of context words (tokens) for Language prompting: {n_ctx}")
        print(f"Number of context words (tokens) for Vision prompting: {cfg.TRAINER.FGPT.N_CTX_VISION}")
        self.ctx = nn.Parameter(ctx_vectors)
                                                    
        self.tokenized_prompts = torch.cat([clip_module.tokenize(p) for p in prompts])                  
                                 
        self.clip_model_zs = load_clip_to_cpu_fgpt(cfg, True).float().cuda()
        
                                                                                 
        self.w_vti = cfg.TRAINER.FGPT.get("W_VTI", 0.0)
        n_ctx_vision = cfg.TRAINER.FGPT.N_CTX_VISION
        vision_depth = cfg.TRAINER.FGPT.PROMPT_DEPTH_VISION
        use_vpt = (n_ctx_vision > 0 and vision_depth > 0)

        if self.w_vti > 0.0 and use_vpt:
                                                          
            self.clip_model_learnable = clip_model.float().cuda()
            print(f"[L_vti] Learnable CLIP (with VPT) stored for image encoding")
        elif self.w_vti > 0.0:
                                                                             
            self.clip_model_learnable = None
            print(f"[L_vti] Using frozen CLIP for image encoding (frozen-CLIP, no VPT)")
        else:
            self.clip_model_learnable = None

        self.n_cls = n_cls
        self.n_ctx = n_ctx

    def construct_prompts(self, ctx, prefix, suffix, label=None):
                                                                               
                                                                   
                                                                  
                                                                     

        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]

        prompts = torch.cat(
            [
                prefix,                  
                ctx,                      
                suffix,                  
            ],
            dim=1,
        )

        return prompts

    def forward(self, tokenized_prompts):
        ctx = self.ctx.float()
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(len(tokenized_prompts), -1, -1)

                                                              
        embedding = self.clip_model_zs.token_embedding(tokenized_prompts)
        prefix = embedding[:, :1, :]
        suffix = embedding[:, 1 + self.n_ctx:, :]
        prompts = self.construct_prompts(ctx, prefix, suffix)

        return prompts


class CustomCLIP(nn.Module):
       
    
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = FGPTPromptLearner(cfg, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts.cuda()                         
        self.text_encoder = TextEncoder(clip_model).float()
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        self.total_epochs = cfg.OPTIM.MAX_EPOCH
        self.n_cls = len(classnames)
        
                            
        self.w_vti = cfg.TRAINER.FGPT.get("W_VTI", 0.0)
        self.use_vti = self.w_vti > 0.0
        
        if self.use_vti:
            print(f"[L_vti] ENABLED with W_VTI={self.w_vti}")
        
    def compute_class_text_features(self, normalize=False):
           
                                                                 
        prompted_embedding = self.prompt_learner(self.tokenized_prompts)
        text_features = self.text_encoder(prompted_embedding, self.tokenized_prompts)
        if normalize:
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features
        
    def compute_zeroshot_text_features(self, normalize=False):
           
        with torch.no_grad():
            text_features = self.prompt_learner.clip_model_zs.encode_text(self.tokenized_prompts)
            if normalize:
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features
        
    def forward(self, prompt_input_text=None, target_text=None, images=None):
           
        if self.prompt_learner.training:
                                                                           
                                                         
            with torch.no_grad():
                target_text_features = self.prompt_learner.clip_model_zs.encode_text(target_text)
                target_text_features = target_text_features / target_text_features.norm(dim=-1, keepdim=True)

            prompted_embeddings = self.prompt_learner(prompt_input_text)
            learned_text_features = self.text_encoder(prompted_embeddings, prompt_input_text)
            learned_text_features = learned_text_features / learned_text_features.norm(dim=-1, keepdim=True)

                                                                               
            if self.use_vti and images is not None:
                                                                                               
                if self.prompt_learner.clip_model_learnable is not None:
                    image_features = self.prompt_learner.clip_model_learnable.encode_image(images)
                else:
                    image_features = self.prompt_learner.clip_model_zs.encode_image(images)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                
                                                                   
                text_features = self.compute_class_text_features(normalize=True)
                
                logit_scale = self.logit_scale.exp()
                vti_logits = logit_scale * image_features @ text_features.t()
                
                return learned_text_features, target_text_features, vti_logits
            
            return learned_text_features, target_text_features
        else:
                                           
            images = prompt_input_text
            with torch.no_grad():
                                    
                if self.use_vti and self.prompt_learner.clip_model_learnable is not None:
                                                  
                    image_features = self.prompt_learner.clip_model_learnable.encode_image(images)
                else:
                                                             
                    image_features = self.prompt_learner.clip_model_zs.encode_image(images)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                                      
                prompted_embedding = self.prompt_learner(self.tokenized_prompts)
                                                            
                text_features = self.text_encoder(prompted_embedding, self.tokenized_prompts)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                logit_scale = self.logit_scale.exp()
                                    
                logits = logit_scale * image_features @ text_features.t()
                return logits
    
@TRAINER_REGISTRY.register()
class FGPT(TrainerX):
       
    
    def check_cfg(self, cfg):
                                           
        assert cfg.TRAINER.FGPT.PREC in ["fp16", "fp32", "amp"]
        assert cfg.TRAINER.FGPT.SA_MODE in ["cosine", "euclidean"],\
            f"SA_MODE must be 'cosine' or 'euclidean', got {cfg.TRAINER.FGPT.SA_MODE}"
        assert cfg.TRAINER.FGPT.MARGIN >= 0,\
            f"MARGIN must be non-negative, got {cfg.TRAINER.FGPT.MARGIN}"
        w_vti = cfg.TRAINER.FGPT.get("W_VTI", 0.0)
        assert w_vti >= 0,\
            f"W_VTI must be non-negative, got {w_vti}"
        if w_vti > 0:
            n_ctx_v = cfg.TRAINER.FGPT.N_CTX_VISION
            depth_v = cfg.TRAINER.FGPT.PROMPT_DEPTH_VISION
            if n_ctx_v > 0 or depth_v > 0:
                assert n_ctx_v > 0 and depth_v > 0,\
                    f"N_CTX_VISION and PROMPT_DEPTH_VISION must be both > 0 or both 0, got N_CTX_VISION={n_ctx_v}, PROMPT_DEPTH_VISION={depth_v}"
                print(f"[L_vti] VPT mode: N_CTX_VISION={n_ctx_v}, PROMPT_DEPTH_VISION={depth_v}")
            else:
                print(f"[L_vti] Frozen mode: using clip_model_zs for image encoding (frozen-CLIP)")
    
    def build_data_loader(self):
                                                                             
        from dassl.data.data_manager import build_data_loader as build_dassl_data_loader
        from dassl.data.transforms import build_transform
        from dassl.data.datasets import build_dataset
        import sys
        
                                          
        is_eval_mode = '--eval-only' in sys.argv
        
        if is_eval_mode:
            print("[Eval-only mode] Building test data loader only...")
                           
            dataset = build_dataset(self.cfg)
            
                                  
            tfm_test = build_transform(self.cfg, is_train=False)
            
                                    
            self.test_loader = build_dassl_data_loader(
                self.cfg,
                sampler_type=self.cfg.DATALOADER.TEST.SAMPLER,
                data_source=dataset.test,
                batch_size=self.cfg.DATALOADER.TEST.BATCH_SIZE,
                tfm=tfm_test,
                is_train=False,
                class_names=dataset.classnames
            )
            
            self.num_classes = dataset.num_classes
            self.num_source_domains = 1
            self.lab2cname = dataset.lab2cname
            
                                       
            self.train_loader_x = None
            self.train_loader_u = None
            self.val_loader = None
            
                                        
            class MinimalDM:
                pass
            self.dm = MinimalDM()
            self.dm.dataset = dataset
            self.dm.num_classes = dataset.num_classes
            self.dm.num_source_domains = 1
            self.dm.lab2cname = dataset.lab2cname
            
            print(f"[Eval-only mode] Loaded {len(dataset.test)} test samples from {dataset.num_classes} classes")
        else:
                                            
            super().build_data_loader()
    
    def build_model(self):
                                   
        import random
        import numpy as np
        
        cfg = self.cfg
        classnames = self.dm.dataset.classnames
        
        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu_fgpt(cfg)
        
        if cfg.TRAINER.FGPT.PREC == "fp32" or cfg.TRAINER.FGPT.PREC == "amp":
            clip_model.float()
            
        print("Building FGPT Custom CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model.float())
        
        print("Turning off gradients in both the image and the text encoder")
        name_to_update = "prompt_learner"
        
        for name, param in self.model.named_parameters():
            if name_to_update not in name:
                                                                                             
                if "VPT" in name:
                    param.requires_grad_(True)
                else:
                    param.requires_grad_(False)
            else:
                if "clip_model_zs" in name:
                    param.requires_grad_(False)
                                                                                     
                elif "clip_model_learnable" in name and "VPT" not in name:
                    param.requires_grad_(False)
                    
                      
        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
        print(f"Parameters to be updated: {enabled}")
        print(f"Parameters count: {len(enabled)}")
        
        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)
            
        self.model.to(self.device)
        
                                                             
                                                                                         
        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)
        
                                                                  
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("VLPromptLearner", self.model, self.optim, self.sched)
        
                                                                           
        use_amp = cfg.TRAINER.FGPT.PREC == "amp"
        if use_amp and cfg.get('DETERMINISTIC', False):
            print("[Warning] AMP disabled in deterministic mode (can cause non-determinism)")
            use_amp = False
        
        self.scaler = GradScaler() if use_amp else None
        
                                   
        self.loss_cm = FineGrainedContextMappingLoss(alpha=cfg.TRAINER.FGPT.W_CM)
        self.loss_vti = VisionTextInteractionLoss()
        
                                                                
        self.loss_sa = MarginBasedSemanticAnchoringLoss(
            margin=cfg.TRAINER.FGPT.MARGIN,
            mode=cfg.TRAINER.FGPT.SA_MODE
        )
        self.loss_div = InterClassPrototypeDiversificationLoss()
        
        print(f"[Loss Config] Margin-based Semantic Anchoring Loss (margin={cfg.TRAINER.FGPT.MARGIN}, mode={cfg.TRAINER.FGPT.SA_MODE})")
        print(f"[Loss Config] Inter-class Prototype Diversification Loss enabled")
        w_vti = cfg.TRAINER.FGPT.get("W_VTI", 0.0)
        if w_vti > 0.0:
            print(f"[Loss Config] Vision-Text Interaction Loss enabled (W_VTI={w_vti})")
            print(f"[Loss Config] Total: L = W_VTI*L_vti + L_cm + W_SA*L_sa + W_DIV*L_div")
        else:
            print(f"[Loss Config] Total: L = L_cm + W_SA*L_sa + W_DIV*L_div")
        
                                                           
        self._cached_zeroshot_features = None
        
                                                          
        self._cached_gpt_prototype_features = None

                                     
        self.enable_grad_diagnostics = cfg.TRAINER.FGPT.get("GRAD_DIAG", False)
        self.grad_diag_freq = cfg.TRAINER.FGPT.get("GRAD_DIAG_FREQ", 50)
        
        if self.enable_grad_diagnostics:
            print(f"[GradDiag] Gradient diagnostics enabled (freq={self.grad_diag_freq})")
        
                                                                                          
                                                               
        self._novel_eval_model = None
        self._novel_val_loader = None
        self._novel_test_loader = None
        self._novel_eval_lab2cname = None
        
                                          
        import sys
        is_eval_mode = '--eval-only' in sys.argv
        
        if is_eval_mode:
            print("\n[Eval-only mode] Skipping novel evaluation resources build...")
        else:
                                                                                              
            rng_states = self._save_rng_states()
            try:
                print("\n[Pre-build] Building novel evaluation model and data loader...")
                self._build_novel_eval_resources()
            finally:
                self._restore_rng_states(rng_states)
    
    def _save_rng_states(self):
                                                      
        import random
        import numpy as np
        
        return {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        }
    
    def _restore_rng_states(self, states):
                                                         
        import random
        import numpy as np
        
        random.setstate(states['python'])
        np.random.set_state(states['numpy'])
        torch.set_rng_state(states['torch'])
        if states['cuda'] is not None:
            torch.cuda.set_rng_state_all(states['cuda'])
    
    def _get_model(self):
           
        return self.model.module if isinstance(self.model, nn.DataParallel) else self.model
    
    def _build_novel_eval_resources(self):
           
        from dassl.data import DataManager
        from copy import deepcopy
        
                                                   
        tmp_cfg = deepcopy(self.cfg)
        tmp_cfg.defrost()
        tmp_cfg.DATASET.SUBSAMPLE_CLASSES = "new"               
        tmp_cfg.freeze()
        
                                            
        tmp_dm = DataManager(tmp_cfg)
        self._novel_val_loader = tmp_dm.val_loader
        self._novel_test_loader = tmp_dm.test_loader
        self._novel_eval_lab2cname = tmp_dm.lab2cname
        
                                        
        classnames = tmp_dm.dataset.classnames
        print(f"[Pre-build] Novel classes ({len(classnames)}): {classnames}")
        
                                           
        clip_model = load_clip_to_cpu_fgpt(tmp_cfg)
        if tmp_cfg.TRAINER.FGPT.PREC == "fp32" or tmp_cfg.TRAINER.FGPT.PREC == "amp":
            clip_model = clip_model.float()
        
        novel_model = CustomCLIP(tmp_cfg, classnames, clip_model.float())
        
                                                            
        for name, param in novel_model.named_parameters():
            if "prompt_learner" not in name:
                if "VPT" not in name:
                    param.requires_grad_(False)
            else:
                if "clip_model_zs" in name:
                    param.requires_grad_(False)
                elif "clip_model_learnable" in name and "VPT" not in name:
                    param.requires_grad_(False)
        
        novel_model.to(self.device)
        
                                                           
        device_count = torch.cuda.device_count()
        if device_count > 1:
            novel_model = nn.DataParallel(novel_model)
        
        self._novel_eval_model = novel_model
        print(f"[Pre-build] Novel evaluation model built successfully.")
    
    def _get_ctx_param(self):
           
        model = self._get_model()
        return model.prompt_learner.ctx

    def _compute_grad_norm(self, loss, param):
           
        grad = torch.autograd.grad(
            loss,
            param,
            retain_graph=True,
            create_graph=False,
            allow_unused=True
        )[0]

        if grad is None:
            return 0.0

        return grad.norm(p=2).item()

    def _compute_grad_vector(self, loss, param):
           
        grad = torch.autograd.grad(
            loss,
            param,
            retain_graph=True,
            create_graph=False,
            allow_unused=True
        )[0]

        if grad is None:
            return None

        return grad.reshape(-1)

    def _safe_cosine_similarity(self, grad_a, grad_b):
           
        if grad_a is None or grad_b is None:
            return 0.0

        norm_a = grad_a.norm(p=2)
        norm_b = grad_b.norm(p=2)

        if norm_a.item() == 0 or norm_b.item() == 0:
            return 0.0

        return F.cosine_similarity(grad_a, grad_b, dim=0).item()

    def _diagnose_loss_gradients(
        self,
        loss_cm,
        loss_kg,
        loss_kd,
        loss_kd_gpt,
        w_kg,
        w_kd,
        w_kd_gpt
    ):
           
        ctx_param = self._get_ctx_param()

                                                                         
        weighted_loss_kg = w_kg * loss_kg
        weighted_loss_kd = w_kd * loss_kd
        weighted_loss_kd_gpt = w_kd_gpt * loss_kd_gpt
        weighted_loss_hsic_all = weighted_loss_kd + weighted_loss_kd_gpt

                        
        grad_cm = self._compute_grad_norm(loss_cm, ctx_param)
        grad_kg = self._compute_grad_norm(weighted_loss_kg, ctx_param)
        grad_kd = self._compute_grad_norm(weighted_loss_kd, ctx_param)
        grad_kd_gpt = self._compute_grad_norm(weighted_loss_kd_gpt, ctx_param)
        grad_hsic_all = self._compute_grad_norm(weighted_loss_hsic_all, ctx_param)

                                                 
        g_cm = self._compute_grad_vector(loss_cm, ctx_param)
        g_kg = self._compute_grad_vector(weighted_loss_kg, ctx_param)
        g_kd = self._compute_grad_vector(weighted_loss_kd, ctx_param)
        g_kd_gpt = self._compute_grad_vector(weighted_loss_kd_gpt, ctx_param)
        g_hsic_all = self._compute_grad_vector(weighted_loss_hsic_all, ctx_param)

                             
        cos_cm_kg = self._safe_cosine_similarity(g_cm, g_kg)
        cos_cm_kd = self._safe_cosine_similarity(g_cm, g_kd)
        cos_cm_kd_gpt = self._safe_cosine_similarity(g_cm, g_kd_gpt)
        cos_cm_hsic_all = self._safe_cosine_similarity(g_cm, g_hsic_all)

        eps = 1e-12

                                                                                
        ratio_kg_cm = grad_kg / (grad_cm + eps)
        ratio_kd_cm = grad_kd / (grad_cm + eps)
        ratio_kd_gpt_cm = grad_kd_gpt / (grad_cm + eps)
        ratio_hsic_all_cm = grad_hsic_all / (grad_cm + eps)

                         
        hsic_dominates = (ratio_hsic_all_cm > 1.5)
        hsic_strong_conflict = (ratio_hsic_all_cm > 1.0 and cos_cm_hsic_all < -0.3)
        hsic_severe_domination = (ratio_hsic_all_cm > 3.0 and cos_cm_hsic_all < -0.3)

        grad_info = {
            "grad_cm": grad_cm,
            "grad_kg": grad_kg,
            "grad_kd": grad_kd,
            "grad_kd_gpt": grad_kd_gpt,
            "grad_hsic_all": grad_hsic_all,
            "ratio_kg_cm": ratio_kg_cm,
            "ratio_kd_cm": ratio_kd_cm,
            "ratio_kd_gpt_cm": ratio_kd_gpt_cm,
            "ratio_hsic_all_cm": ratio_hsic_all_cm,
            "cos_cm_kg": cos_cm_kg,
            "cos_cm_kd": cos_cm_kd,
            "cos_cm_kd_gpt": cos_cm_kd_gpt,
            "cos_cm_hsic_all": cos_cm_hsic_all,
            "flag_hsic_dominates": float(hsic_dominates),
            "flag_hsic_conflict": float(hsic_strong_conflict),
            "flag_hsic_severe": float(hsic_severe_domination),
        }

        return grad_info
    
    def _diagnose_loss_gradients_new(
        self,
        loss_cm,
        loss_sa,
        loss_div,
        w_sa,
        w_div
    ):
           
        ctx_param = self._get_ctx_param()

                                                                         
        weighted_loss_sa = w_sa * loss_sa
        weighted_loss_div = w_div * loss_div

                        
        grad_cm = self._compute_grad_norm(loss_cm, ctx_param)
        grad_sa = self._compute_grad_norm(weighted_loss_sa, ctx_param)
        grad_div = self._compute_grad_norm(weighted_loss_div, ctx_param)

                                                 
        g_cm = self._compute_grad_vector(loss_cm, ctx_param)
        g_sa = self._compute_grad_vector(weighted_loss_sa, ctx_param)
        g_div = self._compute_grad_vector(weighted_loss_div, ctx_param)

                             
        cos_cm_anchor = self._safe_cosine_similarity(g_cm, g_sa)
        cos_cm_div = self._safe_cosine_similarity(g_cm, g_div)

        eps = 1e-12

                                                                                     
        ratio_sa_cm = grad_sa / (grad_cm + eps)
        ratio_div_cm = grad_div / (grad_cm + eps)

                         
        anchor_dominates = (ratio_sa_cm > 1.5)
        div_conflict = (ratio_div_cm > 0.5 and cos_cm_div < -0.3)

        grad_info = {
            "grad_cm": grad_cm,
            "grad_sa": grad_sa,
            "grad_div": grad_div,
            "ratio_sa_cm": ratio_sa_cm,
            "ratio_div_cm": ratio_div_cm,
            "cos_cm_anchor": cos_cm_anchor,
            "cos_cm_div": cos_cm_div,
            "flag_sa_dominates": float(anchor_dominates),
            "flag_div_conflict": float(div_conflict),
        }

        return grad_info
    

    def _get_zeroshot_features(self):
           
        if self._cached_zeroshot_features is None:
            print("Computing and caching zero-shot text features...")
            model = self._get_model()
                                                                              
            self._cached_zeroshot_features = model.compute_zeroshot_text_features(normalize=False)
                                             
            self._cached_zeroshot_features = self._cached_zeroshot_features.to(self.device)
        return self._cached_zeroshot_features
    
    def _get_gpt_prototype_features(self):
           
        if self._cached_gpt_prototype_features is None:
            print("Computing and caching GPT prototype features...")
            model = self._get_model()
            cfg = self.cfg
            
                              
            gpt_path = cfg.TRAINER.FGPT.GPT_PATH
            if not gpt_path or gpt_path == "":
                raise ValueError("GPT_PATH is not configured, cannot compute GPT prototype features")
            
            with open(gpt_path, 'r') as f:
                gpt_prompt_dict = json.load(f)
            
                                                               
            gpt_prompt_dict = {k.lower().replace("_", " "): v for k, v in gpt_prompt_dict.items()}
            
                            
            classnames = self.dm.dataset.classnames
            
                                                
            gpt_features_list = []
            k = 0
            for class_name in classnames:
                class_name_formatted = class_name.lower().replace("_", " ")
                if class_name_formatted in gpt_prompt_dict:
                                                             
                    gpt_descriptions = gpt_prompt_dict[class_name_formatted]
                                               
                    tokenized_gpt = torch.cat([clip.tokenize(p) for p in gpt_descriptions])
                    tokenized_gpt = tokenized_gpt.to(self.device)
                    
                                        
                    with torch.no_grad():
                        gpt_features = model.prompt_learner.clip_model_zs.encode_text(tokenized_gpt)
                                                                 
                        gpt_features = gpt_features.mean(dim=0, keepdim=True)          
                    
                    gpt_features_list.append(gpt_features)
                    k += 1
                else:
                                                                                     
                    print(f"Warning: No GPT prompts for class '{class_name_formatted}', using fallback")
                    fallback_prompt = f"a photo of a {class_name_formatted}."
                    tokenized_fallback = clip.tokenize(fallback_prompt).to(self.device)
                    with torch.no_grad():
                        gpt_features = model.prompt_learner.clip_model_zs.encode_text(tokenized_fallback)
                    gpt_features_list.append(gpt_features)
            
                                                          
            self._cached_gpt_prototype_features = torch.cat(gpt_features_list, dim=0)
            print(f"Total GPT prototype classes: {k}")
            
                                             
            self._cached_gpt_prototype_features = self._cached_gpt_prototype_features.to(self.device)
        
        return self._cached_gpt_prototype_features
        
    def forward_backward(self, batch):
           
        prompt_input_text, target_text, label, images = self.parse_batch_train(batch)
        
        model = self._get_model()
        optim = self.optim
        scaler = self.scaler
        cfg = self.cfg
        
        prec = cfg.TRAINER.FGPT.PREC
        w_vti = cfg.TRAINER.FGPT.get("W_VTI", 0.0)
        
                                               
        if prec == "amp" and cfg.get('DETERMINISTIC', False):
            prec = "fp32"                                                
        
        if prec == "amp":
            with autocast():
                              
                if w_vti > 0.0 and images is not None:
                    learned_text_features, target_text_features, vti_logits = model(
                        prompt_input_text, target_text, images
                    )
                                                             
                    loss_vti = self.loss_vti(vti_logits, label)
                else:
                    learned_text_features, target_text_features = model(prompt_input_text, target_text)
                    loss_vti = None
                
                                                             
                loss_cm = self.loss_cm(learned_text_features, target_text_features)
                
                                                                  
                learned_class_features = model.compute_class_text_features(normalize=False)
                zeroshot_class_features = self._get_zeroshot_features()
                
                                                                              
                loss_sa = self.loss_sa(learned_class_features, zeroshot_class_features)
                
                                                                   
                loss_div = self.loss_div(learned_class_features)
                
                                                                                         
                w_sa = cfg.TRAINER.FGPT.W_SA
                w_div = cfg.TRAINER.FGPT.W_DIV
                loss = loss_cm + w_sa * loss_sa + w_div * loss_div
                if loss_vti is not None:
                    loss = w_vti * loss_vti + loss
                
                                      
                grad_info = {}
                need_grad_diag = (
                    self.enable_grad_diagnostics and
                    ((self.batch_idx % self.grad_diag_freq) == 0)
                )
                
                if need_grad_diag:
                    grad_info = self._diagnose_loss_gradients_new(
                        loss_cm=loss_cm,
                        loss_sa=loss_sa,
                        loss_div=loss_div,
                        w_sa=w_sa,
                        w_div=w_div
                    )
            
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            
            loss_summary = {
                "loss": loss.item(),
                "loss_cm": loss_cm.item(),
                "loss_sa": (w_sa * loss_sa).item(),
                "loss_div": (w_div * loss_div).item(),
            }
            if loss_vti is not None:
                loss_summary["loss_vti"] = (w_vti * loss_vti).item()
            loss_summary.update(grad_info)
        else:
                          
            if w_vti > 0.0 and images is not None:
                learned_text_features, target_text_features, vti_logits = model(
                    prompt_input_text, target_text, images
                )
                                                         
                loss_vti = self.loss_vti(vti_logits, label)
            else:
                learned_text_features, target_text_features = model(prompt_input_text, target_text)
                loss_vti = None
            
                                                         
            loss_cm = self.loss_cm(learned_text_features, target_text_features)
            
                                                              
            learned_class_features = model.compute_class_text_features(normalize=False)
            zeroshot_class_features = self._get_zeroshot_features()
            
                                                                          
            loss_sa = self.loss_sa(learned_class_features, zeroshot_class_features)
            
                                                               
            loss_div = self.loss_div(learned_class_features)
            
                                                                                     
            w_sa = cfg.TRAINER.FGPT.W_SA
            w_div = cfg.TRAINER.FGPT.W_DIV
            loss = loss_cm + w_sa * loss_sa + w_div * loss_div
            if loss_vti is not None:
                loss = w_vti * loss_vti + loss
            
                                  
            grad_info = {}
            need_grad_diag = (
                self.enable_grad_diagnostics and
                ((self.batch_idx % self.grad_diag_freq) == 0)
            )
            
            if need_grad_diag:
                grad_info = self._diagnose_loss_gradients_new(
                    loss_cm=loss_cm,
                    loss_sa=loss_sa,
                    loss_div=loss_div,
                    w_sa=w_sa,
                    w_div=w_div
                )
            
            optim.zero_grad()
            loss.backward()
            optim.step()
            
                                               
            loss_summary = {
                "loss": loss.item(),
                "loss_cm": loss_cm.item(),
                "loss_sa": (w_sa * loss_sa).item(),
                "loss_div": (w_div * loss_div).item(),
            }
            if loss_vti is not None:
                loss_summary["loss_vti"] = (w_vti * loss_vti).item()
            loss_summary.update(grad_info)

                                                              
        if "ratio_div_cm" in loss_summary:
            print(
                f"[GradDiag] epoch={self.epoch} batch={self.batch_idx} "
                f"grad_cm={loss_summary['grad_cm']:.4e} "
                f"grad_sa={loss_summary['grad_sa']:.4e} "
                f"grad_div={loss_summary['grad_div']:.4e} "
                f"ratio_sa_cm={loss_summary['ratio_sa_cm']:.3f} "
                f"ratio_div_cm={loss_summary['ratio_div_cm']:.3f} "
                f"cos_cm_anchor={loss_summary['cos_cm_anchor']:.3f} "
                f"cos_cm_div={loss_summary['cos_cm_div']:.3f}"
            )
            
        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()
            
        return loss_summary
        
    def parse_batch_train(self, batch):
           
        prompt_input_text = batch["prompt_input_text"].to(self.device).squeeze(1)
        target_text = batch["target_text"].to(self.device).squeeze(1)
        label = batch["label"].to(self.device) if torch.is_tensor(batch["label"]) else batch["label"]
        
                                                
        images = None
        if "img" in batch:
            images = batch["img"].to(self.device)
        
        return prompt_input_text, target_text, label, images
        
    def model_inference(self, image):
           
        model = self._get_model()
        
        if model.use_vti:
                                                                                    
            return model(image)
        else:
                                                       
            return model(image)
    
    def after_epoch(self):
           
        cfg = self.cfg
        last_epoch = (self.epoch + 1) == self.max_epoch
        do_test = not cfg.TEST.NO_TEST
        
                                                   
        eval_period = cfg.TRAINER.FGPT.EVAL_PERIOD
        meet_eval_freq = (eval_period > 0) and ((self.epoch + 1) % eval_period == 0)
        
                                    
        meet_checkpoint_freq = (
            (self.epoch + 1) % cfg.TRAIN.CHECKPOINT_FREQ == 0
            if cfg.TRAIN.CHECKPOINT_FREQ > 0 else False
        )
        
                                                             
        if do_test and meet_eval_freq:
            print(f"\n[Periodic Validation] Epoch {self.epoch + 1}/{self.max_epoch}")
            
                                                                                    
            rng_states = self._save_rng_states()
            
            try:
                                             
                base_val_acc = self._evaluate_on_set("base", split="val")
                novel_val_acc = self._evaluate_on_set("novel", split="val")
                
                                       
                if base_val_acc > 0 and novel_val_acc > 0:
                    val_hm = 2 * base_val_acc * novel_val_acc / (base_val_acc + novel_val_acc)
                else:
                    val_hm = 0.0
                
                print(f"[Validation Results] Base-val: {base_val_acc:.2f}%, "
                      f"Novel-val: {novel_val_acc:.2f}%, HM: {val_hm:.2f}%")
                
                                                              
                if cfg.TRAINER.FGPT.SAVE_BEST_MODEL:
                    is_best = val_hm > self.best_result
                    if is_best:
                        self.best_result = val_hm
                        self.save_model(
                            self.epoch,
                            self.output_dir,
                            val_result=val_hm,
                            model_name="model-best.pth.tar"
                        )
                        print(f"[Best Model] Saved with val HM: {val_hm:.2f}% "
                              f"(Base-val: {base_val_acc:.2f}%, Novel-val: {novel_val_acc:.2f}%)")
                
                print()
            finally:
                                                                                             
                self._restore_rng_states(rng_states)

                                                              
        if meet_checkpoint_freq or last_epoch:
            self.save_model(self.epoch, self.output_dir)
    
    def _evaluate_on_set(self, split_type, split="val"):
           
        from dassl.data import DataManager
        from dassl.evaluation import build_evaluator
        import torch
        from tqdm import tqdm
        from copy import deepcopy
        
                                                                  
        subsample_value = "new" if split_type == "novel" else split_type
        
                                                                             
        if split_type == "base":
            return self._evaluate_current_model(split=split)
        
                                                              
        return self._evaluate_novel_split(split=split)
    
    def _evaluate_current_model(self, split="val"):
           
        from dassl.evaluation import build_evaluator
        import torch
        from tqdm import tqdm
        
        print(f"Evaluating on *base-{split}* classes (using current model)")
        
                         
        evaluator = build_evaluator(self.cfg, lab2cname=self.dm.lab2cname)
        evaluator.reset()
        
                                    
        current_model_mode = self.model.training
        
                          
        self.set_model_mode("eval")
        
                                               
        if split == "val":
            data_loader = self.dm.val_loader
        elif split == "test":
            data_loader = self.dm.test_loader
        else:
            raise ValueError(f"Unsupported split: {split}")
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(data_loader)):
                input, label = self.parse_batch_test(batch)
                output = self.model_inference(input)
                evaluator.process(output, label)
        
        results = evaluator.evaluate()
        accuracy = list(results.values())[0]
        
                                         
        if current_model_mode:
            self.set_model_mode("train")
        
        return accuracy
    
    def _evaluate_novel_split(self, split="val"):
           
        from dassl.evaluation import build_evaluator
        import torch
        from tqdm import tqdm
        
                                 
        if self._novel_eval_model is None:
            raise RuntimeError("Novel eval model not built.")
        
        if split == "val":
            data_loader = self._novel_val_loader
        elif split == "test":
            data_loader = self._novel_test_loader
        else:
            raise ValueError(f"Unsupported split: {split}")
        
        print(f"Evaluating on *novel-{split}* classes (using pre-built model)")
        
                                                                          
        source_model = self._get_model()
        source_state = source_model.state_dict()
        novel_state = self._novel_eval_model.state_dict()
        
                                                             
        trainable_param_names = set()
        for name, param in source_model.named_parameters():
            if param.requires_grad:
                trainable_param_names.add(name)
        
                                                            
        copied_count = 0
        skipped_count = 0
        
        for key in novel_state.keys():
                                                                           
            if key not in trainable_param_names:
                skipped_count += 1
                continue
            
                                                 
            if key not in source_state:
                skipped_count += 1
                continue
            
                                                  
            if novel_state[key].shape == source_state[key].shape:
                novel_state[key] = source_state[key]
                copied_count += 1
            else:
                                                                                     
                print(f"[Warning] Shape mismatch for trainable param {key}: "
                      f"{novel_state[key].shape} vs {source_state[key].shape}")
                skipped_count += 1
        
        print(f"[Eval Model] Copied {copied_count} trained parameters, skipped {skipped_count}")
        
                                           
        self._novel_eval_model.load_state_dict(novel_state, strict=False)
        self._novel_eval_model.eval()
        
                                   
        saved_model = self.model
        saved_dm = self.dm
        
        try:
                                                        
            self.model = self._novel_eval_model
            self.dm = type('obj', (object,), {'lab2cname': self._novel_eval_lab2cname})()
            
                             
            evaluator = build_evaluator(self.cfg, lab2cname=self._novel_eval_lab2cname)
            evaluator.reset()
            
                      
            with torch.no_grad():
                for batch_idx, batch in enumerate(tqdm(data_loader)):
                    input, label = self.parse_batch_test(batch)
                    output = self.model_inference(input)
                    evaluator.process(output, label)
            
            results = evaluator.evaluate()
            accuracy = list(results.values())[0]
            
            return accuracy
            
        finally:
                                                     
            self.model = saved_model
            self.dm = saved_dm
                                       
            self._cached_zeroshot_features = None
            self._cached_gpt_prototype_features = None
    
    def _diagnose_model_consistency(self):
           
        import torch
        from copy import deepcopy
        
        print("=" * 80)
        print("[Diagnostic] Model Consistency Check")
        print("=" * 80)
        
                          
        data_loader = self.dm.test_loader
        batch = next(iter(data_loader))
        input_data, label = self.parse_batch_test(batch)
        
                              
        if isinstance(input_data, (list, tuple)):
            input_data = [x.to(self.device) for x in input_data]
        else:
            input_data = input_data.to(self.device)
        
                                          
        self.set_model_mode("eval")
        with torch.no_grad():
            output_current = self.model_inference(input_data)
            output_current_np = output_current.cpu().numpy()
        
                                     
        saved_state = deepcopy(self._get_model().state_dict())
        
                               
        import tempfile
        import os
        temp_dir = tempfile.mkdtemp()
        self.save_model(self.epoch, temp_dir)
        
                                 
        model_name = self.get_model_names()[0]
        model_path = os.path.join(temp_dir, model_name, f"model.pth.tar-{self.epoch + 1}")
        
        if os.path.exists(model_path):
            print(f"[Diagnostic] Loading model from: {model_path}")
            self.load_model(temp_dir, epoch=self.epoch + 1)
            
                                             
            self.set_model_mode("eval")
            with torch.no_grad():
                output_loaded = self.model_inference(input_data)
                output_loaded_np = output_loaded.cpu().numpy()
            
                                
            diff = abs(output_current_np - output_loaded_np)
            max_diff = diff.max()
            mean_diff = diff.mean()
            
            print(f"[Diagnostic] Output comparison:")
            print(f"  Current model output shape: {output_current_np.shape}")
            print(f"  Loaded model output shape:  {output_loaded_np.shape}")
            print(f"  Max absolute difference:    {max_diff:.6e}")
            print(f"  Mean absolute difference:   {mean_diff:.6e}")
            
            if max_diff < 1e-5:
                print(f"  ✅ PASS: Outputs are identical (diff < 1e-5)")
            elif max_diff < 1e-3:
                print(f"  ⚠️  WARNING: Small difference detected (diff = {max_diff:.6e})")
            else:
                print(f"  ❌ FAIL: Large difference detected (diff = {max_diff:.6e})")
                print(f"  This indicates save/load cycle is NOT preserving model correctly!")
            
                                            
            pred_current = output_current_np.argmax(axis=1)
            pred_loaded = output_loaded_np.argmax(axis=1)
            match_rate = (pred_current == pred_loaded).mean()
            
            print(f"\n[Diagnostic] Prediction comparison:")
            print(f"  Current predictions:  {pred_current[:5]}")
            print(f"  Loaded predictions:   {pred_loaded[:5]}")
            print(f"  Match rate:           {match_rate:.2%}")
            
            if match_rate == 1.0:
                print(f"  ✅ PASS: All predictions match")
            else:
                print(f"  ❌ FAIL: Predictions differ!")
        else:
            print(f"[Diagnostic] Model file not found: {model_path}")
        
                                         
        print(f"\n[Diagnostic] Restoring original model state...")
        self._get_model().load_state_dict(saved_state)
        print(f"[Diagnostic] Model restored.")
        print("=" * 80)
        print()
    
    def test_best_model(self):
           
        print("\n[Final Test] Loading best model and evaluating on test sets...")
        
                                              
        self.load_model(self.output_dir)
        
                         
        rng_states = self._save_rng_states()
        
        try:
                                   
            base_test_acc = self._evaluate_on_set("base", split="test")
            novel_test_acc = self._evaluate_on_set("novel", split="test")
            
                                   
            if base_test_acc > 0 and novel_test_acc > 0:
                test_hm = 2 * base_test_acc * novel_test_acc / (base_test_acc + novel_test_acc)
            else:
                test_hm = 0.0
            
            print(f"[Final Test Results] Base-test: {base_test_acc:.2f}%, "
                  f"Novel-test: {novel_test_acc:.2f}%, HM: {test_hm:.2f}%")
            
            return {
                "base_test_acc": base_test_acc,
                "novel_test_acc": novel_test_acc,
                "test_hm": test_hm
            }
        finally:
                                
            self._restore_rng_states(rng_states)
        
    def load_model(self, directory, epoch=None):
           
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return
            
        names = self.get_model_names()
        
                                            
        if epoch is None:
                                                      
            final_model = self.cfg.TEST.FINAL_MODEL
            if final_model == "best_val":
                model_file = "model-best.pth.tar"
                print(f"[Load Model] Loading best model (TEST.FINAL_MODEL=best_val): {model_file}")
            else:                         
                                                                               
                epoch = self.cfg.OPTIM.MAX_EPOCH
                model_file = f"model.pth.tar-{epoch}"
                print(f"[Load Model] Loading last epoch model (TEST.FINAL_MODEL={final_model}): {model_file}")
        else:
                                       
            model_file = f"model.pth.tar-{epoch}"
            print(f"[Load Model] Loading model from epoch {epoch}: {model_file}")
            
        for name in names:
            import os.path as osp
            from dassl.utils import load_checkpoint
            
            model_path = osp.join(directory, name, model_file)
            
            if not osp.exists(model_path):
                raise FileNotFoundError(f'Model not found at "{model_path}"')
                
            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            loaded_epoch = checkpoint["epoch"]
            
                                        
            if "prompt_learner.token_prefix" in state_dict:
                del state_dict["prompt_learner.token_prefix"]
            if "prompt_learner.token_suffix" in state_dict:
                del state_dict["prompt_learner.token_suffix"]
                
            print(f"Loading weights to {name} from \"{model_path}\" (epoch = {loaded_epoch})")
            self._models[name].load_state_dict(state_dict, strict=False)
            
                                               
        self._cached_zeroshot_features = None
        self._cached_gpt_prototype_features = None
