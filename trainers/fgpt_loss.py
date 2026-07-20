import torch
import torch.nn as nn
import torch.nn.functional as F


class VisionTextInteractionLoss(nn.Module):
    def forward(self, logits, labels):
        return F.cross_entropy(logits, labels)


class KnowledgeGuidedLoss(nn.Module):
    
    def __init__(self, mode="cosine"):
        super().__init__()
        assert mode in ["cosine", "mse"], f"Unknown mode: {mode}"
        self.mode = mode
        
    def forward(self, learned_features, zeroshot_features):
           
        if self.mode == "cosine":
                                                                         
            learned_features = F.normalize(learned_features, p=2, dim=-1)
            zeroshot_features = F.normalize(zeroshot_features, p=2, dim=-1)
            cos_sim = F.cosine_similarity(learned_features, zeroshot_features, dim=-1)
            loss = 1.0 - cos_sim.mean()
        else:       
                                                         
            loss = F.mse_loss(learned_features, zeroshot_features)
            
        return loss


class RelationalKnowledgeGuidedLoss(nn.Module):
       

    def __init__(self, mode="mse", temperature=1.0, detach_target=True):
        super().__init__()
        assert mode in ["mse", "kl"], f"Unknown relation mode: {mode}"
        self.mode = mode
        self.temperature = temperature
        self.detach_target = detach_target

    def _build_relation_matrix(self, features):
           
        features = F.normalize(features, p=2, dim=-1)
        sim_matrix = torch.matmul(features, features.t())
        return sim_matrix

    def forward(self, learned_features, zeroshot_features):
           
        sim_learned = self._build_relation_matrix(learned_features)
        sim_zeroshot = self._build_relation_matrix(zeroshot_features)

        if self.detach_target:
            sim_zeroshot = sim_zeroshot.detach()

                                                                         
        C = sim_learned.size(0)
        eye = torch.eye(C, device=sim_learned.device, dtype=torch.bool)
        sim_learned = sim_learned.masked_fill(eye, 0.0)
        sim_zeroshot = sim_zeroshot.masked_fill(eye, 0.0)

        if self.mode == "mse":
            loss = F.mse_loss(sim_learned, sim_zeroshot)

        else:        
            tau = self.temperature
            log_prob_learned = F.log_softmax(sim_learned / tau, dim=-1)
            prob_zeroshot = F.softmax(sim_zeroshot / tau, dim=-1)
            loss = F.kl_div(log_prob_learned, prob_zeroshot, reduction="batchmean")

        return loss


class HSICLoss(nn.Module):
       
    
    def __init__(self):
        super().__init__()
        
    def forward(self, learned_features, zeroshot_features):
           
                               
        C = learned_features.size(0)
        
                                                    
        learned_features = F.normalize(learned_features, p=2, dim=-1)
        zeroshot_features = F.normalize(zeroshot_features, p=2, dim=-1)
        
                                                           
        K_learned = torch.matmul(learned_features, learned_features.t())
        K_zeroshot = torch.matmul(zeroshot_features, zeroshot_features.t())
        
                                                          
                     
        H = torch.eye(C, device=learned_features.device, dtype=learned_features.dtype)
        H = H - (1.0 / C)
        
                                     
        K_learned_centered = torch.matmul(torch.matmul(H, K_learned), H)
        K_zeroshot_centered = torch.matmul(torch.matmul(H, K_zeroshot), H)
        
                                                                
                                                                  
        hsic = torch.sum(K_learned_centered * K_zeroshot_centered)
        
                                                   
                                                                   
        hsic = hsic / ((C - 1) ** 2)
        
        return hsic


class FineGrainedContextMappingLoss(nn.Module):
       
    
    def __init__(self, alpha=1000.0):
        super().__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss()
        
    def forward(self, learned_features, gpt_features):
           
                            
        learned_features = F.normalize(learned_features, p=2, dim=-1)
        gpt_features = F.normalize(gpt_features, p=2, dim=-1)
        
                               
        loss = self.mse(learned_features, gpt_features) * self.alpha
        
        return loss


class MarginBasedSemanticAnchoringLoss(nn.Module):
       
    
    def __init__(self, margin=0.5, mode="cosine"):
        super().__init__()
        assert mode in ["cosine", "euclidean"], f"Unknown mode: {mode}"
        self.margin = margin
        self.mode = mode
        
    def forward(self, learned_features, zeroshot_features):
           
        C = learned_features.size(0)
        
                                                
        learned_norm = F.normalize(learned_features, p=2, dim=-1)
        zeroshot_norm = F.normalize(zeroshot_features, p=2, dim=-1)
        
        if self.mode == "cosine":
                                                                           
                                             
            cos_sim = torch.matmul(learned_norm, zeroshot_norm.t())          
            dist_matrix = 1.0 - cos_sim                   
        else:             
                                               
                                                                              
            learned_sq = (learned_features ** 2).sum(dim=-1, keepdim=True)          
            zeroshot_sq = (zeroshot_features ** 2).sum(dim=-1, keepdim=True)          
            dist_matrix = learned_sq + zeroshot_sq.t() - 2 * torch.matmul(learned_features, zeroshot_features.t())
            dist_matrix = F.relu(dist_matrix)                                          
            dist_matrix = torch.sqrt(dist_matrix + 1e-8)          
        
                                          
        dist_positive = torch.diag(dist_matrix)       
        
                                                                                     
                                                 
                          
        dist_positive_expanded = dist_positive.unsqueeze(1).expand(C, C)          
        
                           
        hinge = self.margin + dist_positive_expanded - dist_matrix          
        
                                    
        mask = 1.0 - torch.eye(C, device=learned_features.device, dtype=learned_features.dtype)
        hinge = hinge * mask
        
                      
        loss = F.relu(hinge).sum() / (C * (C - 1) + 1e-8)
        
        return loss


class InterClassPrototypeDiversificationLoss(nn.Module):
       
    
    def __init__(self):
        super().__init__()
        
    def forward(self, learned_features):
           
        C = learned_features.size(0)
        
                            
        Z_norm = F.normalize(learned_features, p=2, dim=-1)          
        
                             
        G = torch.matmul(Z_norm, Z_norm.t())          
        
                                 
        I = torch.eye(C, device=learned_features.device, dtype=learned_features.dtype)
        
                                
        loss = torch.norm(G - I, p='fro') ** 2
        
                                                       
        loss = loss / (C * C)
        
        return loss
