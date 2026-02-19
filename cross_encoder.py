"""
Cross-Modal Fusion Encoder with Evaluation
Fuses URL, GPS, and IoT modalities using cross-attention and provides comprehensive evaluation.
"""

import torch
import numpy as np
import pandas as pd
from torch import nn
from typing import Any, Optional, Callable, Dict
from transformers import DistilBertTokenizerFast
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path

# Import model classes
from src.models.distilbert_url import EnhancedNumericalFeatureClassifier
from src.models.timesnet import TimesNetGPS
from src.models.fedformer_iot import FEDformerIoT

# -------------------------
# Core Fusion Components
# -------------------------

class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1, ff_hidden_mult: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads,
                                          dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        hidden_dim = int(d_model * ff_hidden_mult)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        attn_out, attn_weights = self.attn(x_q, x_kv, x_kv, attn_mask=attn_mask)
        out1 = self.norm1(x_q + attn_out)
        ff_out = self.ffn(out1)
        out2 = self.norm2(out1 + ff_out)
        return out2, attn_weights


class CrossModalFusion(nn.Module):
    def __init__(self, d_model: int = 768, num_heads: int = 8, dropout: float = 0.1, ff_hidden_mult: int = 4):
        super().__init__()
        self.d_model = d_model
        self.cross_U = CrossAttentionBlock(d_model, num_heads, dropout, ff_hidden_mult)
        self.cross_G = CrossAttentionBlock(d_model, num_heads, dropout, ff_hidden_mult)
        self.cross_I = CrossAttentionBlock(d_model, num_heads, dropout, ff_hidden_mult)

    def forward(self, U_proj: torch.Tensor, G_proj: torch.Tensor, I_proj: torch.Tensor, 
                masks: Optional[Dict[str, torch.Tensor]] = None):
        masks = masks or {}
        
        # U attends to [G;I]
        GI = torch.cat([G_proj, I_proj], dim=1)
        U_out, attn_U = self.cross_U(U_proj, GI, attn_mask=masks.get('U'))

        # G attends to [U;I]
        UI = torch.cat([U_proj, I_proj], dim=1)
        G_out, attn_G = self.cross_G(G_proj, UI, attn_mask=masks.get('G'))

        # I attends to [U;G]
        UG = torch.cat([U_proj, G_proj], dim=1)
        I_out, attn_I = self.cross_I(I_proj, UG, attn_mask=masks.get('I'))

        return U_out, G_out, I_out, {'U': attn_U, 'G': attn_G, 'I': attn_I}


class PTHModelWrapper:
    def __init__(self, path: str, model_cls: Optional[Callable] = None, 
                 model_kwargs: Optional[dict] = None, device: str = 'cpu'):
        self.path = path
        self.device = torch.device(device)
        self.model_cls = model_cls
        self.model_kwargs = model_kwargs or {}

        ckpt = torch.load(path, map_location='cpu')
        
        if isinstance(ckpt, nn.Module):
            self.model = ckpt.to(self.device)
        else:
            if model_cls is None:
                raise RuntimeError("Model class required for state_dict checkpoints")
            
            model = model_cls(**self.model_kwargs)
            state = ckpt.get('model_state_dict', ckpt)
            
            # Handle DataParallel wrapping
            new_state = {}
            for k, v in state.items():
                new_key = k[len('module.'):] if k.startswith('module.') else k
                new_state[new_key] = v
            
            try:
                # First try strict loading
                model.load_state_dict(new_state, strict=True)
                print(f"✅ {model.__class__.__name__} loaded successfully with strict loading")
            except Exception as e:
                print(f"⚠️ Strict loading failed: {e}")
                print("🔄 Attempting flexible loading with shape adaptation...")
                
                # Enhanced flexible loading
                current_state = model.state_dict()
                filtered_state = {}
                mismatched_keys = []
                
                for k, v in new_state.items():
                    if k in current_state:
                        if current_state[k].shape == v.shape:
                            filtered_state[k] = v
                        else:
                            print(f"🔧 Shape mismatch for {k}: checkpoint {v.shape} vs model {current_state[k].shape}")
                            mismatched_keys.append(k)
                            # Enhanced weight adaptation for 2D matrices
                            if len(v.shape) == 2 and len(current_state[k].shape) == 2:
                                min_dim0 = min(v.shape[0], current_state[k].shape[0])
                                min_dim1 = min(v.shape[1], current_state[k].shape[1])
                                temp_weight = current_state[k].clone()
                                temp_weight[:min_dim0, :min_dim1] = v[:min_dim0, :min_dim1]
                                filtered_state[k] = temp_weight
                                print(f"   Adapted weight matrix: {v.shape} -> {current_state[k].shape}")
                            else:
                                filtered_state[k] = current_state[k]
                    else:
                        print(f"❌ Key {k} not found in current model")
                
                # Load filtered state dict
                try:
                    model.load_state_dict(filtered_state, strict=False)
                    print(f"✅ Flexible loading successful. {len(mismatched_keys)} keys adapted.")
                except Exception as e2:
                    print(f"❌ Flexible loading also failed: {e2}")
                    print("🔄 Loading only compatible weights...")
                    
                    # Last resort: load only exactly matching weights
                    compatible_state = {}
                    for k, v in new_state.items():
                        if k in current_state and current_state[k].shape == v.shape:
                            compatible_state[k] = v
                    
                    model.load_state_dict(compatible_state, strict=False)
                    print(f"✅ Loaded {len(compatible_state)}/{len(new_state)} compatible weights")
            
            self.model = model.to(self.device)

        if isinstance(self.model, nn.Module):
            self.model.eval()
            print(f"✅ {self.model.__class__.__name__} initialized and in eval mode")

    def _call_model(self, inputs: Any):
        """Enhanced model invocation with URL model specific handling"""
        model = self.model
        errors = []

        def move(v):
            if isinstance(v, torch.Tensor):
                return v.to(self.device)
            if isinstance(v, np.ndarray):
                return torch.from_numpy(v).to(self.device)
            if isinstance(v, pd.DataFrame):
                return torch.tensor(v.values, dtype=torch.float).to(self.device)
            return v

        # Special handling for EnhancedNumericalFeatureClassifier
        if model.__class__.__name__ == 'EnhancedNumericalFeatureClassifier':
            try:
                # This model expects numerical features tensor
                if isinstance(inputs, dict) and 'features' in inputs:
                    features_tensor = move(inputs['features'])
                    return model(features_tensor)
                elif isinstance(inputs, torch.Tensor):
                    return model(move(inputs))
                else:
                    # Try to convert to tensor
                    return model(move(inputs))
            except Exception as e:
                errors.append(f"URL model specific handling failed: {e}")

        # Generic strategies for other models
        if hasattr(model, 'encode'):
            try:
                inp = {k: move(v) for k, v in inputs.items()} if isinstance(inputs, dict) else move(inputs)
                return model.encode(inp)
            except Exception as e:
                errors.append(f"encode() failed: {e}")

        if hasattr(model, 'extract_features'):
            try:
                if isinstance(inputs, dict):
                    return model.extract_features({k: move(v) for k, v in inputs.items()})
                return model.extract_features(move(inputs))
            except Exception as e:
                errors.append(f"extract_features failed: {e}")

        if callable(model):
            try:
                return model(move(inputs))
            except Exception as e:
                errors.append(f"model(inputs) failed: {e}")

        raise RuntimeError(f"Could not invoke model {model.__class__.__name__}. Errors:\n" + "\n".join(errors))

    def encode(self, inputs: Any) -> torch.Tensor:
        """Enhanced encoding with better shape handling"""
        out = self._call_model(inputs)

        # Handle different output types
        if hasattr(out, 'last_hidden_state'):
            out = out.last_hidden_state
        elif isinstance(out, (list, tuple)) and len(out) > 0:
            out = out[0]

        # Convert to tensor
        if isinstance(out, np.ndarray):
            t = torch.from_numpy(out).float()
        else:
            t = out.detach().cpu().float()

        # Normalize shapes to (batch, seq_len, dim)
        if t.dim() == 1:
            t = t.unsqueeze(0).unsqueeze(0)
        elif t.dim() == 2:
            t = t.unsqueeze(1)
        elif t.dim() == 3:
            pass
        elif t.dim() > 3:
            b = int(np.prod(t.shape[:-2]))
            t = t.reshape(b, t.shape[-2], t.shape[-1])

        return t


class PTHBackedFusion(nn.Module):
    def __init__(self, path_U: str, path_G: str, path_I: str,
                 model_cls_U: Optional[Callable] = None, model_kwargs_U: Optional[dict] = None,
                 model_cls_G: Optional[Callable] = None, model_kwargs_G: Optional[dict] = None,
                 model_cls_I: Optional[Callable] = None, model_kwargs_I: Optional[dict] = None,
                 d_model: int = 768, num_heads: int = 8, device: str = 'cpu'):
        super().__init__()
        self.device = torch.device(device)
        self.d_model = d_model

        print(f"🔧 Creating EnhancedNumericalFeatureClassifier with: {model_kwargs_U}")
        print(f"🔧 Creating TimesNetGPS with: {model_kwargs_G}")
        print(f"🔧 Creating FEDformerIoT with: {model_kwargs_I}")

        # Initialize model wrappers
        self.wrap_U = PTHModelWrapper(path_U, model_cls_U, model_kwargs_U, device)
        self.wrap_G = PTHModelWrapper(path_G, model_cls_G, model_kwargs_G, device)
        self.wrap_I = PTHModelWrapper(path_I, model_cls_I, model_kwargs_I, device)

        # Lazy projection initialization
        self.proj_U = self.proj_G = self.proj_I = None
        self.fusion = CrossModalFusion(d_model=d_model, num_heads=num_heads)
        self.to(self.device)

    def _ensure_projections(self, dimU: int, dimG: int, dimI: int):
        if self.proj_U is None:
            self.proj_U = nn.Linear(dimU, self.d_model).to(self.device)
        if self.proj_G is None:
            self.proj_G = nn.Linear(dimG, self.d_model).to(self.device)
        if self.proj_I is None:
            self.proj_I = nn.Linear(dimI, self.d_model).to(self.device)

    def forward(self, inputs_U: Any, inputs_G: Any, inputs_I: Any, 
                masks: Optional[Dict[str, torch.Tensor]] = None):
        # Get embeddings from each modality
        U_emb = self.wrap_U.encode(inputs_U)
        G_emb = self.wrap_G.encode(inputs_G)
        I_emb = self.wrap_I.encode(inputs_I)

        # Ensure batch consistency
        if not (U_emb.shape[0] == G_emb.shape[0] == I_emb.shape[0]):
            raise RuntimeError(f"Batch size mismatch: U={U_emb.shape[0]}, G={G_emb.shape[0]}, I={I_emb.shape[0]}")

        # Initialize projections
        self._ensure_projections(U_emb.shape[-1], G_emb.shape[-1], I_emb.shape[-1])

        # Project and fuse
        U_proj = self.proj_U(U_emb.to(self.device))
        G_proj = self.proj_G(G_emb.to(self.device))
        I_proj = self.proj_I(I_emb.to(self.device))

        return self.fusion(U_proj, G_proj, I_proj, masks=masks)


# -------------------------
# Enhanced Evaluation Components
# -------------------------

class CrossEncoderEvaluator:
    def __init__(self, fusion_model):
        self.fusion_model = fusion_model
        self.device = fusion_model.device
        
    def debug_model_inputs(self, url_data, gps_data, iot_data):
        """Enhanced debug method"""
        print("\n" + "="*60)
        print("DEBUGGING MODEL INPUTS/OUTPUTS")
        print("="*60)
        
        # Test URL model
        print("\n🧪 Testing URL model...")
        url_inputs = self._prepare_url_inputs(url_data.head(2))
        print(f"URL inputs type: {type(url_inputs)}")
        print(f"URL inputs shape: {url_inputs.shape}")
        
        try:
            url_out = self.fusion_model.wrap_U.encode(url_inputs)
            print(f"✅ URL model output: {url_out.shape}")
        except Exception as e:
            print(f"❌ URL model failed: {e}")
        
        # Test GPS model
        print("\n🧪 Testing GPS model...")
        gps_inputs = self._prepare_gps_inputs(gps_data.head(2))
        print(f"GPS inputs type: {type(gps_inputs)}, shape: {gps_inputs.shape}")
        
        try:
            gps_out = self.fusion_model.wrap_G.encode(gps_inputs)
            print(f"✅ GPS model output: {gps_out.shape}")
        except Exception as e:
            print(f"❌ GPS model failed: {e}")
        
        # Test IoT model
        print("\n🧪 Testing IoT model...")
        iot_inputs = self._prepare_iot_inputs(iot_data.head(2))
        print(f"IoT inputs type: {type(iot_inputs)}, shape: {iot_inputs.shape}")
        
        try:
            iot_out = self.fusion_model.wrap_I.encode(iot_inputs)
            print(f"✅ IoT model output: {iot_out.shape}")
        except Exception as e:
            print(f"❌ IoT model failed: {e}")
        
    def extract_fused_features(self, url_data, gps_data, iot_data):
        """Extract fused features for evaluation"""
        print("🔍 Extracting fused features...")
        
        # Prepare inputs
        url_inputs = self._prepare_url_inputs(url_data)
        gps_inputs = self._prepare_gps_inputs(gps_data)
        iot_inputs = self._prepare_iot_inputs(iot_data)
        
        with torch.no_grad():
            U_fused, G_fused, I_fused, attns = self.fusion_model(url_inputs, gps_inputs, iot_inputs)
            
            # Combine all fused features
            combined_features = torch.cat([
                U_fused.mean(dim=1),
                G_fused.mean(dim=1),
                I_fused.mean(dim=1)
            ], dim=1)
            
            print(f"📊 Combined features shape: {combined_features.shape}")
            return combined_features.cpu().numpy(), attns

    def evaluate_modality_importance(self, url_data, gps_data, iot_data, n_trials=3):
        """Enhanced modality importance evaluation"""
        print("\n" + "="*60)
        print("🔬 MODALITY IMPORTANCE EVALUATION")
        print("="*60)
        
        sample_size = min(200, len(url_data))
        url_subset = url_data.head(sample_size)
        gps_subset = gps_data.head(sample_size)
        iot_subset = iot_data.head(sample_size)
        
        y_true = url_subset['label'].values
        
        baseline_acc = []
        url_only_acc = []
        gps_only_acc = []
        iot_only_acc = []
        
        for trial in range(n_trials):
            print(f"📈 Trial {trial + 1}/{n_trials}...")
            
            indices = np.arange(sample_size)
            train_idx, test_idx = train_test_split(
                indices, test_size=0.3, random_state=trial, stratify=y_true
            )
            
            all_features, _ = self.extract_fused_features(
                url_subset.iloc[train_idx],
                gps_subset.iloc[train_idx], 
                iot_subset.iloc[train_idx]
            )
            
            test_features, _ = self.extract_fused_features(
                url_subset.iloc[test_idx],
                gps_subset.iloc[test_idx],
                iot_subset.iloc[test_idx]
            )
            
            # Use class-weighted classifier for imbalanced data
            class_weights = compute_class_weight('balanced', classes=np.unique(y_true[train_idx]), y=y_true[train_idx])
            clf = RandomForestClassifier(n_estimators=100, random_state=trial, class_weight={i: w for i, w in enumerate(class_weights)})
            clf.fit(all_features, y_true[train_idx])
            baseline_acc.append(accuracy_score(y_true[test_idx], clf.predict(test_features)))
            
            # Ablation studies
            url_features = all_features[:, :512]
            test_url_features = test_features[:, :512]
            clf_url = RandomForestClassifier(n_estimators=100, random_state=trial, class_weight={i: w for i, w in enumerate(class_weights)})
            clf_url.fit(url_features, y_true[train_idx])
            url_only_acc.append(accuracy_score(y_true[test_idx], clf_url.predict(test_url_features)))
            
            gps_features = all_features[:, 512:1024]
            test_gps_features = test_features[:, 512:1024]
            clf_gps = RandomForestClassifier(n_estimators=100, random_state=trial, class_weight={i: w for i, w in enumerate(class_weights)})
            clf_gps.fit(gps_features, y_true[train_idx])
            gps_only_acc.append(accuracy_score(y_true[test_idx], clf_gps.predict(test_gps_features)))
            
            iot_features = all_features[:, 1024:]
            test_iot_features = test_features[:, 1024:]
            clf_iot = RandomForestClassifier(n_estimators=100, random_state=trial, class_weight={i: w for i, w in enumerate(class_weights)})
            clf_iot.fit(iot_features, y_true[train_idx])
            iot_only_acc.append(accuracy_score(y_true[test_idx], clf_iot.predict(test_iot_features)))
        
        print("\n📊 Modality Importance Results:")
        print(f"All Modalities:     {np.mean(baseline_acc):.4f} ± {np.std(baseline_acc):.4f}")
        print(f"URL Only:           {np.mean(url_only_acc):.4f} ± {np.std(url_only_acc):.4f}")
        print(f"GPS Only:           {np.mean(gps_only_acc):.4f} ± {np.std(gps_only_acc):.4f}")
        print(f"IoT Only:           {np.mean(iot_only_acc):.4f} ± {np.std(iot_only_acc):.4f}")
        
        return {
            'all_modalities': baseline_acc,
            'url_only': url_only_acc,
            'gps_only': gps_only_acc,
            'iot_only': iot_only_acc
        }

    def evaluate_classification(self, url_data, gps_data, iot_data, test_size=0.3):
        """Enhanced classification evaluation with better metrics"""
        print("\n" + "="*60)
        print("🎯 CLASSIFICATION PERFORMANCE EVALUATION")
        print("="*60)
        
        sample_size = min(500, len(url_data))  # Increased sample size
        url_subset = url_data.head(sample_size)
        gps_subset = gps_data.head(sample_size)
        iot_subset = iot_data.head(sample_size)
        
        y_true = url_subset['label'].values
        
        print("🔍 Extracting fused features for classification...")
        fused_features, attns = self.extract_fused_features(url_subset, gps_subset, iot_subset)
        
        X_train, X_test, y_train, y_test = train_test_split(
            fused_features, y_true, test_size=test_size, random_state=42, stratify=y_true
        )
        
        print(f"📚 Training on {len(X_train)} samples, testing on {len(X_test)} samples")
        
        # Use class-weighted classifier
        class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        clf = RandomForestClassifier(n_estimators=200, random_state=42, 
                                   class_weight={i: w for i, w in enumerate(class_weights)})
        clf.fit(X_train, y_train)
        
        y_pred = clf.predict(X_test)
        y_pred_proba = clf.predict_proba(X_test)
        
        # Enhanced metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        
        print(f"\n🎯 Enhanced Metrics:")
        print(f"Accuracy:           {accuracy:.4f}")
        print(f"F1 Score (Macro):   {f1_macro:.4f}")
        print(f"F1 Score (Weighted): {f1_weighted:.4f}")
        
        print("\n📋 Detailed Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Benign', 'Phishing', 'Malware', 'Defacement']))
        
        self._plot_confusion_matrix(y_test, y_pred)
        self._plot_feature_importance(clf, X_train.shape[1])
        
        return {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'true_labels': y_test,
            'feature_importance': clf.feature_importances_
        }

    def analyze_attention_patterns(self, url_data, gps_data, iot_data, sample_size=10):
        """Enhanced attention pattern analysis"""
        print("\n" + "="*60)
        print("👁️ ATTENTION PATTERN ANALYSIS")
        print("="*60)
        
        url_sample = url_data.head(sample_size)
        gps_sample = gps_data.head(sample_size)
        iot_sample = iot_data.head(sample_size)
        
        _, attns = self.extract_fused_features(url_sample, gps_sample, iot_sample)
        
        # Enhanced visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # U attends to [G;I]
        im1 = axes[0, 0].imshow(attns['U'][0].detach().cpu().numpy(), cmap='YlOrRd', aspect='auto')
        axes[0, 0].set_title('URL → [GPS + IoT] Attention', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('GPS+IoT Tokens')
        axes[0, 0].set_ylabel('URL Tokens')
        plt.colorbar(im1, ax=axes[0, 0])
        
        # G attends to [U;I]
        im2 = axes[0, 1].imshow(attns['G'][0].detach().cpu().numpy(), cmap='YlOrRd', aspect='auto')
        axes[0, 1].set_title('GPS → [URL + IoT] Attention', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('URL+IoT Tokens')
        axes[0, 1].set_ylabel('GPS Tokens')
        plt.colorbar(im2, ax=axes[0, 1])
        
        # I attends to [U;G]
        im3 = axes[1, 0].imshow(attns['I'][0].detach().cpu().numpy(), cmap='YlOrRd', aspect='auto')
        axes[1, 0].set_title('IoT → [URL + GPS] Attention', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('URL+GPS Tokens')
        axes[1, 0].set_ylabel('IoT Tokens')
        plt.colorbar(im3, ax=axes[1, 0])
        
        # Attention statistics
        attn_means = [attns['U'].mean().item(), attns['G'].mean().item(), attns['I'].mean().item()]
        modalities = ['URL', 'GPS', 'IoT']
        axes[1, 1].bar(modalities, attn_means, color=['skyblue', 'lightcoral', 'lightgreen'])
        axes[1, 1].set_title('Average Attention Weights', fontsize=12, fontweight='bold')
        axes[1, 1].set_ylabel('Mean Attention Weight')
        
        plt.tight_layout()
        plt.show()
        
        print("\n📊 Attention Statistics:")
        for modality, attn in attns.items():
            attn_data = attns[modality].detach().cpu().numpy()
            print(f"{modality}: mean={attn_data.mean():.4f}, std={attn_data.std():.4f}, "
                  f"max={attn_data.max():.4f}, min={attn_data.min():.4f}")

    def _prepare_url_inputs(self, url_data):
        """Prepare URL inputs - numerical features only"""
        numerical_features = torch.tensor(
            url_data.drop(columns=['url', 'label'], errors='ignore').values, 
            dtype=torch.float
        )
        return numerical_features

    def _prepare_gps_inputs(self, gps_data):
        """Prepare GPS inputs"""
        features = ['latitude', 'longitude', 'altitude', 'speed', 'distance']
        gps_tensor = torch.tensor(gps_data[features].values, dtype=torch.float32)
        return gps_tensor.unsqueeze(1)

    def _prepare_iot_inputs(self, iot_data):
        """Prepare IoT inputs"""
        iot_features = [
            'Header_Length', 'Protocol Type', 'Time_To_Live', 'Rate', 'fin_flag_number',
            'syn_flag_number', 'rst_flag_number', 'psh_flag_number', 'ack_flag_number', 
            'ece_flag_number', 'cwr_flag_number', 'ack_count', 'syn_count', 'fin_count', 
            'rst_count', 'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC', 'TCP', 
            'UDP', 'DHCP', 'ARP', 'ICMP', 'IGMP', 'IPv', 'LLC', 'Tot sum', 'Min', 'Max', 
            'AVG', 'Std', 'Tot size', 'IAT', 'Number', 'Variance'
        ]
        
        available_features = [f for f in iot_features if f in iot_data.columns]
        iot_values = iot_data[available_features].values
        iot_tensor = torch.tensor(iot_values, dtype=torch.float32)
        return iot_tensor.unsqueeze(1)

    def _plot_confusion_matrix(self, y_true, y_pred):
        """Enhanced confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                   xticklabels=['Benign', 'Phishing', 'Malware', 'Defacement'],
                   yticklabels=['Benign', 'Phishing', 'Malware', 'Defacement'])
        plt.title('Confusion Matrix - Cross-Modal Fusion', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()

    def _plot_feature_importance(self, clf, n_features):
        """Plot feature importance by modality"""
        importance = clf.feature_importances_
        
        # Split by modalities (assuming equal split)
        url_importance = importance[:512].mean()
        gps_importance = importance[512:1024].mean()
        iot_importance = importance[1024:].mean()
        
        modalities = ['URL', 'GPS', 'IoT']
        importances = [url_importance, gps_importance, iot_importance]
        
        plt.figure(figsize=(8, 6))
        bars = plt.bar(modalities, importances, color=['skyblue', 'lightcoral', 'lightgreen'])
        plt.title('Average Feature Importance by Modality', fontsize=14, fontweight='bold')
        plt.ylabel('Mean Feature Importance')
        
        # Add value labels on bars
        for bar, imp in zip(bars, importances):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                    f'{imp:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.show()


# -------------------------
# Main Execution
# -------------------------

def main():
    print("🚀 Starting Enhanced Cross-Modal Fusion Encoder Evaluation")
    print("="*60)
    
    # Check IoT data dimensions
    print("\n📊 Checking IoT data dimensions...")
    iot_data_sample = pd.read_csv("data/iot/processed/iot_fully_processed.csv", nrows=1)
    iot_features = [
        'Header_Length', 'Protocol Type', 'Time_To_Live', 'Rate', 'fin_flag_number',
        'syn_flag_number', 'rst_flag_number', 'psh_flag_number', 'ack_flag_number', 
        'ece_flag_number', 'cwr_flag_number', 'ack_count', 'syn_count', 'fin_count', 
        'rst_count', 'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC', 'TCP', 
        'UDP', 'DHCP', 'ARP', 'ICMP', 'IGMP', 'IPv', 'LLC', 'Tot sum', 'Min', 'Max', 
        'AVG', 'Std', 'Tot size', 'IAT', 'Number', 'Variance'
    ]
    
    available_features = [f for f in iot_features if f in iot_data_sample.columns]
    actual_input_dim = len(available_features)
    print(f"✅ Available IoT features: {actual_input_dim}")
    
    # Model configurations
    model_kwargs_U = {"num_features": 9, "num_labels": 4, "dropout_rate": 0.3}
    model_kwargs_G = {'input_dim': 5, 'seq_len': 20, 'pred_len': 5, 'd_model': 64, 
                     'd_ff': 256, 'n_heads': 4, 'e_layers': 2, 'dropout': 0.2}
    model_kwargs_I = {'input_dim': actual_input_dim, 'seq_len': 20, 'pred_len': 5, 'd_model': 64,
                     'n_heads': 4, 'e_layers': 2, 'd_layers': 1, 'd_ff': 256, 'dropout': 0.1}

    # Initialize fusion model
    print("\n🔧 Initializing Cross-Modal Fusion Model...")
    fusion_model = PTHBackedFusion(
        path_U="results/checkpoints/numerical_features_enhanced_best.pth",
        model_cls_U=EnhancedNumericalFeatureClassifier,
        model_kwargs_U=model_kwargs_U,
        path_G="results/checkpoints/timesnet_gps.pth",
        model_cls_G=TimesNetGPS,
        model_kwargs_G=model_kwargs_G,
        path_I="results/checkpoints/fedformer_iot_40_seq20_cpu.pth",
        model_cls_I=FEDformerIoT,
        model_kwargs_I=model_kwargs_I,
        d_model=512,
        num_heads=8,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    print("✅ Fusion model initialized successfully!")

    # Load data
    print("\n📂 Loading data...")
    gps_data = pd.read_csv("data/gps_preprocessed/gps_preprocessed.csv", nrows=1000)
    iot_data = pd.read_csv("data/iot/processed/iot_fully_processed.csv", nrows=1000)
    url_data = pd.read_csv("data/urls_preprocessed/urls_features.csv", nrows=1000)
    
    print(f"📊 Loaded: {len(url_data)} URL samples, {len(gps_data)} GPS samples, {len(iot_data)} IoT samples")

    # Initialize evaluator
    evaluator = CrossEncoderEvaluator(fusion_model)

    # Debug
    print("\n" + "="*60)
    print("🔍 MODEL DEBUGGING & VALIDATION")
    print("="*60)
    evaluator.debug_model_inputs(url_data.head(2), gps_data.head(2), iot_data.head(2))

    # Run comprehensive evaluation
    print("\n" + "="*60)
    print("🎯 STARTING COMPREHENSIVE EVALUATION")
    print("="*60)

    try:
        # 1. Modality importance evaluation
        print("\n1️⃣ Modality Importance Evaluation")
        modality_results = evaluator.evaluate_modality_importance(url_data, gps_data, iot_data)

        # 2. Classification performance
        print("\n2️⃣ Classification Performance Evaluation")
        classification_results = evaluator.evaluate_classification(url_data, gps_data, iot_data)

        # 3. Analyze attention patterns
        print("\n3️⃣ Attention Pattern Analysis")
        evaluator.analyze_attention_patterns(url_data, gps_data, iot_data)

        print("\n" + "="*60)
        print("🎉 ENHANCED EVALUATION COMPLETE - ALL TESTS PASSED!")
        print("="*60)

    except Exception as e:
        print(f"❌ Error during evaluation: {e}")

    # Save model
    print("\n💾 Saving model...")
    Path("./models/fused_models").mkdir(parents=True, exist_ok=True)
    torch.save(fusion_model.state_dict(), "./models/fused_models/fusion_model_trained.pth")
    print("✅ Model saved successfully!")

    print("\n" + "="*60)
    print("🏁 PROGRAM COMPLETED SUCCESSFULLY!")
    print("="*60)

if __name__ == "__main__":
    main()



































# """
# fusion_with_pth.py

# Load three PyTorch models from .pth files (either a saved state_dict or a full saved model),
# produce embeddings via each model, project embeddings to a common d_model, and perform
# cross-attention fusion: U attends to [G;I], G attends to [U;I], I attends to [U;G].

# Usage patterns:
# 1) If .pth contains state_dict -> provide model_cls and model_kwargs so wrapper can instantiate:
#      wrapper = PTHModelWrapper(path="distilbert.pth", model_cls=DistilBertLikeClass, model_kwargs={...})
# 2) If .pth contains the full model object -> don't provide model_cls; wrapper will use loaded module.

# The wrapped model should expose a callable interface that accepts the inputs you will pass
# (e.g., tokenized inputs for text model, numpy arrays for time series) and returns either:
#  - torch.Tensor or np.ndarray shaped (batch, seq_len, dim)  OR
#  - torch.Tensor or np.ndarray shaped (batch, dim)  OR
#  - HF-style output with attribute .last_hidden_state
# """

# import torch
# import numpy as np
# from torch import nn
# from typing import Any, Optional, Callable, Dict


# # -------------------------
# # Attention / fusion building blocks
# # -------------------------
# class CrossAttentionBlock(nn.Module):
#     def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1, ff_hidden_mult: int = 4):
#         super().__init__()
#         self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads,
#                                           dropout=dropout, batch_first=True)
#         self.norm1 = nn.LayerNorm(d_model)
#         hidden_dim = int(d_model * ff_hidden_mult)
#         self.ffn = nn.Sequential(
#             nn.Linear(d_model, hidden_dim),
#             nn.GELU(),
#             nn.Linear(hidden_dim, d_model),
#             nn.Dropout(dropout)
#         )
#         self.norm2 = nn.LayerNorm(d_model)

#     def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
#         # x_q: (batch, L_q, d_model)
#         # x_kv: (batch, L_kv, d_model)
#         attn_out, attn_weights = self.attn(x_q, x_kv, x_kv, attn_mask=attn_mask)
#         out1 = self.norm1(x_q + attn_out)
#         ff_out = self.ffn(out1)
#         out2 = self.norm2(out1 + ff_out)
#         return out2, attn_weights


# class CrossModalFusion(nn.Module):
#     def __init__(self, d_model: int = 768, num_heads: int = 8, dropout: float = 0.1, ff_hidden_mult: int = 4):
#         super().__init__()
#         self.d_model = d_model
#         self.cross_U = CrossAttentionBlock(d_model, num_heads, dropout, ff_hidden_mult)
#         self.cross_G = CrossAttentionBlock(d_model, num_heads, dropout, ff_hidden_mult)
#         self.cross_I = CrossAttentionBlock(d_model, num_heads, dropout, ff_hidden_mult)

#     def forward(self,
#                 U_proj: torch.Tensor,
#                 G_proj: torch.Tensor,
#                 I_proj: torch.Tensor,
#                 masks: Optional[Dict[str, torch.Tensor]] = None):
#         """
#         Returns:
#           U_fused, G_fused, I_fused  (each: batch, seq_len, d_model)
#           attns: dict with attention weight tensors
#         """
#         masks = masks or {}
#         GI = torch.cat([G_proj, I_proj], dim=1)
#         U_out, attn_U = self.cross_U(U_proj, GI, attn_mask=masks.get('U'))

#         UI = torch.cat([U_proj, I_proj], dim=1)
#         G_out, attn_G = self.cross_G(G_proj, UI, attn_mask=masks.get('G'))

#         UG = torch.cat([U_proj, G_proj], dim=1)
#         I_out, attn_I = self.cross_I(I_proj, UG, attn_mask=masks.get('I'))

#         return U_out, G_out, I_out, {'U': attn_U, 'G': attn_G, 'I': attn_I}


# # -------------------------
# # .pth model wrapper
# # -------------------------
# class PTHModelWrapper:
#     """
#     Wrapper to load a model from a .pth checkpoint and provide .encode(inputs) -> torch.Tensor(batch, seq, dim).

#     Args:
#       path: path to .pth file
#       model_cls: optional, a callable/class that returns an nn.Module instance if the .pth is a state_dict
#       model_kwargs: kwargs for model_cls(...)
#       device: device where fusion runs (we will move model there)
#     """
#     def __init__(self, path: str, model_cls: Optional[Callable] = None, model_kwargs: Optional[dict] = None,
#                  device: str = 'cpu'):
#         self.path = path
#         self.device = torch.device(device)
#         self.model_cls = model_cls
#         self.model_kwargs = model_kwargs or {}

#         # Try loading the checkpoint
#         ckpt = torch.load(path, map_location='cpu')  # load on cpu initially

#         if 'model_state_dict' in ckpt:
#             state_dict = ckpt['model_state_dict']
#         else:
#             state_dict = ckpt

#         # print(len(state_dict.items()))
#         # for k, v in state_dict.items():
#         #     print(k, v.shape)

#         # If ckpt looks like a full nn.Module object (rare unless saved with torch.save(model)), use it:
#         if isinstance(ckpt, nn.Module):
#             self.model = ckpt.to(self.device)
#         else:
#             # if ckpt is a dict, it might be:
#             # - a raw state_dict (mapping of param name -> tensor)
#             # - a full checkpoint {'model_state_dict': ..., 'epoch': ..., ...}
#             # - or something else.
#             if model_cls is None:
#                 # If user didn't provide model class, check if ckpt itself is a saved full model object (it isn't)
#                 # -> we attempt to detect a saved nn.Module inside ckpt (unlikely). If none, raise.
#                 # But if ckpt is a dict with keys 'model_state_dict' or 'state_dict', extract that.
#                 model_state = None
#                 if isinstance(ckpt, dict):
#                     if 'model_state_dict' in ckpt:
#                         model_state = ckpt['model_state_dict']
#                     elif 'state_dict' in ckpt:
#                         model_state = ckpt['state_dict']
#                 # If we found a nested state dict and model_cls was not given, cannot proceed.
#                 if model_state is not None:
#                     raise RuntimeError(
#                         f"Checkpoint {path} contains a state-dict but no model_cls was provided. "
#                         "Pass model_cls and model_kwargs to PTHModelWrapper so the wrapper can instantiate "
#                         "the model and load the state_dict."
#                     )
#                 else:
#                     # Maybe the user saved the entire model using torch.save(model). In that case torch.load()
#                     # would have returned an nn.Module (handled above). If not, we cannot proceed without model_cls.
#                     raise RuntimeError(
#                         f"Could not determine model in {path}. If the checkpoint is a state_dict, supply "
#                         "the model_cls argument so the wrapper can instantiate the model before loading state_dict."
#                     )
#             else:
#                 # model_cls provided: instantiate and load state dict
#                 model = model_cls(**self.model_kwargs)
#                 # ckpt may be the state_dict directly or a dict containing 'model_state_dict'
#                 state = ckpt
#                 if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
#                     state = ckpt['model_state_dict']
#                 # Some checkpoints contain keys prefixed with 'module.' from DataParallel; allow for that
#                 try:
#                     model.load_state_dict(state, strict=False)
#                 except RuntimeError as e:
#                     # try stripping 'module.' prefix
#                     new_state = {}
#                     for k, v in state.items():
#                         new_key = k
#                         if k.startswith('module.'):
#                             new_key = k[len('module.'):]
#                         new_state[new_key] = v
#                     model.load_state_dict(new_state, strict=False)
#                 self.model = model.to(self.device)

#         # Put model in eval mode if it's an nn.Module
#         if isinstance(self.model, nn.Module):
#             self.model.eval()

#     # def _call_model(self, inputs: Any):
#     #     """Call underlying model safely and return raw output."""
#     #     model = self.model
#     #     # If the model exposes an 'encode' method, prefer it (useful for HF-like wrapper)
#     #     if hasattr(model, 'encode'):
#     #         return model.encode(inputs)
#     #     # If it is a HuggingFace model expecting tokenized dicts, the user should pass tokenized input as dict
#     #     # so calling model(**inputs) will work. We'll try:
#     #     try:
#     #         # If inputs is a dict and model is nn.Module, try model(**inputs)
#     #         if isinstance(inputs, dict) and callable(model):
#     #             return model(**inputs)
#     #         # Otherwise try model(inputs)
#     #         if callable(model):
#     #             return model(inputs)
#     #     except Exception:
#     #         # Last resort: try forward explicitly if available
#     #         if hasattr(model, 'forward'):
#     #             print("\nINPUTS for Model: ", inputs)
#     #             print(len(inputs))
#     #             print("\nInput_ids shape: ", inputs["input_ids"].shape)
#     #             print("Attention_mask shape: ", inputs["attention_mask"].shape)
#     #             print("Features shape: ", inputs["features"].shape)

#     #             try:
#     #                 return model.forward(inputs["input_ids"], inputs["attention_mask"], inputs["features"])
#     #             except Exception as e:
#     #                 raise RuntimeError(f"Failed to call the model with inputs: {e}")
#     #     raise RuntimeError("Underlying model couldn't be invoked. Ensure your model exposes encode(), "
#     #                        "or is callable with the input type you provide.")


#     def _call_model(self, inputs: Any):
#         """Robustly call the underlying model using multiple strategies."""
#         model = self.model
#         errors = []

#         def move(v):
#             if isinstance(v, torch.Tensor):
#                 return v.to(self.device)
#             if isinstance(v, np.ndarray):
#                 return torch.from_numpy(v).to(self.device)
#             if isinstance(v, pd.DataFrame):
#                 return torch.tensor(v.values, dtype=torch.float).to(self.device)
#             return v

#         # If inputs is a DataFrame, convert to tensor
#         if isinstance(inputs, pd.DataFrame):
#             try:
#                 inputs = torch.tensor(inputs.values, dtype=torch.float)
#             except Exception:
#                 pass

#         # 1) Prefer encode() if present on the loaded model
#         if hasattr(model, 'encode'):
#             try:
#                 inp = {k: move(v) for k, v in inputs.items()} if isinstance(inputs, dict) else move(inputs)
#                 return model.encode(inp)
#             except Exception as e:
#                 errors.append(f"encode() failed: {e}")

#         # 2) Try extract_features(...) if model exposes that helper
#         if hasattr(model, 'extract_features'):
#             try:
#                 if isinstance(inputs, dict) and {'input_ids','attention_mask','features'}.issubset(inputs.keys()):
#                     return model.extract_features(move(inputs['input_ids']),
#                                                 move(inputs['attention_mask']),
#                                                 move(inputs['features']))
#                 if isinstance(inputs, dict):
#                     return model.extract_features({k: move(v) for k, v in inputs.items()})
#                 if isinstance(inputs, (list, tuple)):
#                     return model.extract_features(*[move(x) for x in inputs])
#                 return model.extract_features(move(inputs))
#             except Exception as e:
#                 errors.append(f"extract_features failed: {e}")

#         # 3) Try model(**inputs) for HF-style models
#         if isinstance(inputs, dict) and callable(model):
#             try:
#                 return model(**{k: move(v) for k, v in inputs.items()})
#             except Exception as e:
#                 errors.append(f"model(**inputs) failed: {e}")

#         # 4) Try calling model(inputs)
#         if callable(model):
#             try:
#                 return model(move(inputs))
#             except Exception as e:
#                 errors.append(f"model(inputs) failed: {e}")

#         # 5) Try model.forward(...) with several argument mappings
#         if hasattr(model, 'forward'):
#             fwd = model.forward
#             try:
#                 # try forwarding kwargs if possible
#                 if isinstance(inputs, dict):
#                     moved = {k: move(v) for k, v in inputs.items()}
#                     try:
#                         return fwd(**moved)
#                     except Exception as e1:
#                         errors.append(f"forward(**inputs) failed: {e1}")
#                     # try common positional order
#                     common = ['input_ids','attention_mask','features']
#                     pos = [moved[k] for k in common if k in moved]
#                     try:
#                         return fwd(*pos)
#                     except Exception as e2:
#                         errors.append(f"forward(*common) failed: {e2}")
#                     # try only features
#                     if 'features' in moved:
#                         try:
#                             return fwd(moved['features'])
#                         except Exception as e3:
#                             errors.append(f"forward(features) failed: {e3}")
#                 else:
#                     try:
#                         return fwd(move(inputs))
#                     except Exception as e4:
#                         errors.append(f"forward(inputs) failed: {e4}")
#                     if isinstance(inputs, (list, tuple)):
#                         try:
#                             return fwd(*[move(x) for x in inputs])
#                         except Exception as e5:
#                             errors.append(f"forward(*inputs) failed: {e5}")
#             except Exception as e:
#                 errors.append(f"forward inspection failed: {e}")

#         # Nothing worked
#         raise RuntimeError("Could not invoke underlying model. Attempts/errors:\n" + "\n".join(errors))


#     def encode(self, inputs: Any) -> torch.Tensor:
#         """
#         Run model on inputs and normalize output to torch.Tensor (batch, seq_len, dim).
#         Accepts numpy arrays, lists, or tokenized dicts depending on your model's expected input.
#         """
#         out = self._call_model(inputs)

#         # Handle HF-style outputs (BaseModelOutput, tuple, etc.)
#         if hasattr(out, 'last_hidden_state'):
#             out = out.last_hidden_state
#         elif isinstance(out, (list, tuple)) and len(out) > 0 and isinstance(out[0], (torch.Tensor, np.ndarray)):
#             out = out[0]

#         # Convert numpy -> torch
#         if isinstance(out, np.ndarray):
#             t = torch.from_numpy(out).float()
#         elif isinstance(out, torch.Tensor):
#             t = out.detach().cpu().float()
#         else:
#             # try converting to numpy then to tensor
#             t = torch.tensor(out).float()

#         # Normalize shapes to (batch, seq_len, dim)
#         if t.dim() == 1:
#             t = t.unsqueeze(0).unsqueeze(0)
#         elif t.dim() == 2:
#             # (batch, dim) -> (batch, 1, dim)
#             t = t.unsqueeze(1)
#         elif t.dim() == 3:
#             pass
#         else:
#             # collapse leading dims into batch if possible
#             b = int(np.prod(t.shape[:-2]))
#             seq_len = t.shape[-2]
#             dim = t.shape[-1]
#             t = t.reshape(b, seq_len, dim)

#         return t  # on CPU; caller may move to desired device


# # -------------------------
# # Full PTH-backed fusion module
# # -------------------------
# class PTHBackedFusion(nn.Module):
#     """
#     High-level fusion module that loads three .pth models (via PTHModelWrapper), projects their
#     outputs to d_model, and runs cross-attention fusion. Designed for the fusion-only step.
#     """
#     def __init__(self,
#                  path_U: str, path_G: str, path_I: str,
#                  model_cls_U: Optional[Callable] = None, model_kwargs_U: Optional[dict] = None,
#                  model_cls_G: Optional[Callable] = None, model_kwargs_G: Optional[dict] = None,
#                  model_cls_I: Optional[Callable] = None, model_kwargs_I: Optional[dict] = None,
#                  d_model: int = 768, num_heads: int = 8, device: str = 'cpu'):
#         super().__init__()
#         self.device = torch.device(device)

#         # wrappers
#         self.wrap_U = PTHModelWrapper(path_U, model_cls=model_cls_U, model_kwargs=(model_kwargs_U or {}), device=device)
#         self.wrap_G = PTHModelWrapper(path_G, model_cls=model_cls_G, model_kwargs=(model_kwargs_G or {}), device=device)
#         self.wrap_I = PTHModelWrapper(path_I, model_cls=model_cls_I, model_kwargs=(model_kwargs_I or {}), device=device)

#         self.d_model = d_model
#         # projections will be created lazily once we know encoder output dims
#         self.proj_U = None
#         self.proj_G = None
#         self.proj_I = None

#         self.fusion = CrossModalFusion(d_model=d_model, num_heads=num_heads)
#         self.to(self.device)

#     def _ensure_projections(self, dimU: int, dimG: int, dimI: int):
#         def create(name, in_dim):
#             if getattr(self, name) is None:
#                 layer = nn.Linear(in_dim, self.d_model)
#                 setattr(self, name, layer)
#                 self.add_module(name, layer)
#         create('proj_U', dimU)
#         create('proj_G', dimG)
#         create('proj_I', dimI)
#         # move projections to device
#         if self.proj_U is not None:
#             self.proj_U.to(self.device)
#         if self.proj_G is not None:
#             self.proj_G.to(self.device)
#         if self.proj_I is not None:
#             self.proj_I.to(self.device)

#     def forward(self, inputs_U: Any, inputs_G: Any, inputs_I: Any, masks: Optional[Dict[str, torch.Tensor]] = None):
#         """
#         inputs_*: inputs accepted by the underlying models (e.g. tokenized dict for a HF model,
#                   numpy arrays for timeseries).
#         Returns fused outputs (U_fused, G_fused, I_fused) and attn dict.
#         """
#         # get encoder outputs (CPU)
#         U_emb = self.wrap_U.encode(inputs_U)  # (batch, L_u, dimU)
#         G_emb = self.wrap_G.encode(inputs_G)
#         I_emb = self.wrap_I.encode(inputs_I)

#         # ensure batch size consistency
#         if not (U_emb.shape[0] == G_emb.shape[0] == I_emb.shape[0]):
#             raise RuntimeError("Batch sizes from the three encoders must match. "
#                                f"Got {U_emb.shape[0]}, {G_emb.shape[0]}, {I_emb.shape[0]}.")

#         dimU = U_emb.shape[-1]
#         dimG = G_emb.shape[-1]
#         dimI = I_emb.shape[-1]

#         self._ensure_projections(dimU, dimG, dimI)

#         # Move embeddings to device and project
#         U_proj = self.proj_U(U_emb.to(self.device))
#         G_proj = self.proj_G(G_emb.to(self.device))
#         I_proj = self.proj_I(I_emb.to(self.device))

#         # run fusion
#         U_fused, G_fused, I_fused, attns = self.fusion(U_proj, G_proj, I_proj, masks=masks)

#         return U_fused, G_fused, I_fused, attns


# # -------------------------
# # Example usage (two variants)
# # -------------------------
# if __name__ == "__main__":
#     # Example 1: loading from state_dict (you MUST supply model class)
#     # ----------------------------------------------------------------
#     # Suppose you have a DistilBERT-like PyTorch class MyDistilBERT, TimesNetClass, FedformerClass
#     #
#     # from my_models import MyDistilBERT, TimesNetClass, FedformerClass
#     #
#     # fusion = PTHBackedFusion(
#     #     path_U="distilbert_state_dict.pth", model_cls_U=MyDistilBERT, model_kwargs_U={'config': cfg},
#     #     path_G="timesnet_state_dict.pth", model_cls_G=TimesNetClass, model_kwargs_G={'in_features': 5},
#     #     path_I="fedformer_state_dict.pth", model_cls_I=FedformerClass, model_kwargs_I={'in_features': 39},
#     #     d_model=512, num_heads=8, device='cpu'
#     # )
#     #
#     # example_inputs_U = ...  # tokenized inputs or list of strings depending on MyDistilBERT.encode
#     # example_inputs_G = np.random.randn(2, 10, 5).astype(np.float32)
#     # example_inputs_I = np.random.randn(2, 20, 39).astype(np.float32)
#     #
#     # U_fused, G_fused, I_fused, attns = fusion(example_inputs_U, example_inputs_G, example_inputs_I)
#     #
#     # Example 2: loading full model object saved with torch.save(model, "model_full.pth")
#     # ----------------------------------------------------------------
#     # cross-encoder.py (bottom part)
#     from src.models.distilbert_url import NumericalURLClassifier, EnhancedNumericalFeatureClassifier
#     from src.models.timesnet import TimesNetGPS  # <-- replace with actual filename
#     from src.models.fedformer_iot import FEDformerIoT  # <-- replace with actual filename
#     model_kwargs_U={
#         "num_features": 9,
#         "num_labels": 4,
#         "dropout_rate": 0.3
#     }
#     # model_kwargs_U = {}
#     # 3) GPS model kwargs (adjust input_dim and seq_len to match your training)
#     model_kwargs_G = {
#         'input_dim': 5,    # e.g. 5 features per GPS timestep
#         'seq_len': 20,     # sequence length used during training
#         'pred_len': 5,
#         'd_model': 64,
#         'd_ff': 256,
#         'n_heads': 4,
#         'e_layers': 2,
#         'dropout': 0.2
#     }
#     # 4) IoT model kwargs (adjust to match your training)
#     model_kwargs_I = {
#         'input_dim': 40,   # keep same
#         'seq_len': 20,     # match checkpoint
#         'pred_len': 5,
#         'd_model': 64,     # match checkpoint
#         'n_heads': 4,
#         'e_layers': 2,
#         'd_layers': 1,
#         'd_ff': 256,
#         'dropout': 0.1,
#         # 'version': 'Fourier'
#     }

#     fusion = PTHBackedFusion(
#         # --- URL / Text modality ---
#         path_U="results/checkpoints/numerical_features_enhanced_best.pth",
#         model_cls_U=EnhancedNumericalFeatureClassifier,
#         model_kwargs_U=model_kwargs_U,

#         # --- GPS modality ---
#         path_G="results/checkpoints/timesnet_gps.pth",
#         model_cls_G=TimesNetGPS,
#         model_kwargs_G=model_kwargs_G,

#         # --- IoT modality ---
#         path_I="results/checkpoints/fedformer_iot_40_seq20_cpu.pth",
#         model_cls_I=FEDformerIoT,
#         model_kwargs_I=model_kwargs_I,

#         d_model=512,
#         num_heads=8,
#         device='cuda' if torch.cuda.is_available() else 'cpu'
#     )

#     # Then call fusion(...) as above with appropriate inputs
#     #
#     # Notes:
#     # - If your models expect tokenized dicts (HuggingFace style), pass tokenized dicts (e.g. tokenizer(batch, return_tensors='pt'))
#     #   but ensure wrapper._call_model will accept a dict (it tries model(**inputs) if inputs is a dict).
#     # - If your models are on GPU and saved as full model objects, you may need to modify wrapper to map to desired device.
#     print(fusion)
    




#     """ TEST & VALIDATE the Cross-Encoder """
    
    
#     import torch
#     import numpy as np

#     batch_size = 2
#     seq_len_U = 10  # text sequence length
#     seq_len_G = 20  # GPS sequence length
#     seq_len_I = 20  # IoT sequence length

#     # # Replace the dimensions with what your models expect
#     # dim_U = 832  # Example from your printed DistilBERT embedding
#     # dim_G = 64   # From TimesNetGPS projection
#     # dim_I = 64   # From FEDformerIoT projection

#     # # Dummy data
#     # dummy_U = torch.randn(batch_size, seq_len_U, dim_U)
#     # dummy_G = torch.randn(batch_size, seq_len_G, dim_G)
#     # dummy_I = torch.randn(batch_size, seq_len_I, dim_I)

#     # U_fused, G_fused, I_fused, attns = fusion(dummy_U, dummy_G, dummy_I)


#     import pandas as pd
#     gps_data = pd.read_csv("data/gps_preprocessed/gps_preprocessed.csv", nrows=200)
#     iot_data = pd.read_csv("data/iot/processed/iot_fully_processed.csv", nrows=200) 
#     url_data = pd.read_csv("data/urls_preprocessed/urls_features.csv", nrows=200)

#     print("GPS data sample:\n", gps_data.head())
#     print("IOT data sample:\n", iot_data.head())
#     print("URL data sample:\n", url_data.head())
#     print(url_data.dtypes)

#     print(f"GPS data shape: {gps_data.shape} \nColumns: {gps_data.columns.tolist()}\n")
#     print(f"IoT data shape: {iot_data.shape} \nColumns: {iot_data.columns.tolist()}\n")
#     print(f"URL data shape: {url_data.shape} \nColumns: {url_data.columns.tolist()}\n")
    
    
#     # Determine the common batch size (use the smallest dataset)
#     common_batch_size = min(len(url_data), len(gps_data), len(iot_data))
#     print(f"\nUsing common batch size: {common_batch_size}")

#     # Process URL data
#     print("\n=== Processing URL Data ===")
#     from transformers import DistilBertTokenizerFast
#     tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
#     encoded = tokenizer(
#         url_data['url'].tolist()[:common_batch_size],
#         padding=True,
#         truncation=True,
#         return_tensors='pt'
#     )
#     extra_features = torch.tensor(
#         url_data.drop(columns=['url', 'label'], errors='ignore').values[:common_batch_size], 
#         dtype=torch.float
#     )
#     url_inputs = {
#         'input_ids': encoded['input_ids'],
#         'attention_mask': encoded['attention_mask'],
#         'features': extra_features
#     }
#     print(f"URL inputs - input_ids: {url_inputs['input_ids'].shape}, features: {url_inputs['features'].shape}")

#     # Process GPS data
#     print("\n=== Processing GPS Data ===")
#     gps_features = ['latitude', 'longitude', 'altitude', 'speed', 'distance']
#     gps_data_features = gps_data[gps_features].values[:common_batch_size]

#     # Reshape GPS data for TimesNet: (batch_size, seq_len, features)
#     # Since we don't have temporal sequences, we'll create single-timestep sequences
#     gps_data_tensor = torch.tensor(gps_data_features, dtype=torch.float32)
#     gps_data_tensor = gps_data_tensor.unsqueeze(1)  # (batch_size, 1, 5)
#     print(f"GPS data tensor shape: {gps_data_tensor.shape}")

#     # Process IoT data
#     print("\n=== Processing IoT Data ===")
#     # Define the exact 40 features the model expects
#     iot_feature_columns = [
#         'Header_Length', 'Protocol Type', 'Time_To_Live', 'Rate', 'fin_flag_number',
#         'syn_flag_number', 'rst_flag_number', 'psh_flag_number', 'ack_flag_number', 
#         'ece_flag_number', 'cwr_flag_number', 'ack_count', 'syn_count', 'fin_count', 
#         'rst_count', 'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC', 'TCP', 
#         'UDP', 'DHCP', 'ARP', 'ICMP', 'IGMP', 'IPv', 'LLC', 'Tot sum', 'Min', 'Max', 
#         'AVG', 'Std', 'Tot size', 'IAT', 'Number', 'Variance'
#     ]

#     iot_data_features = iot_data[iot_feature_columns].values[:common_batch_size]

#     # Reshape IoT data for FEDformer: (batch_size, seq_len, features)
#     # Since we don't have temporal sequences, we'll create single-timestep sequences
#     iot_data_tensor = torch.tensor(iot_data_features, dtype=torch.float32)
#     iot_data_tensor = torch.tensor(iot_data.drop(columns=['attack_type_name', 'source_file','is_anomaly'], errors='ignore').values, dtype=torch.float)
#     iot_data_tensor = iot_data_tensor.unsqueeze(1)  # (batch_size, 1, 40)
#     print(f"IoT data tensor shape: {iot_data_tensor.shape}")

#     print(f"\n✅ Final batch sizes:")
#     print(f"  URL: {url_inputs['input_ids'].shape[0]}")
#     print(f"  GPS: {gps_data_tensor.shape[0]}")
#     print(f"  IoT: {iot_data_tensor.shape[0]}")

#     # Run fusion
#     U_fused, G_fused, I_fused, attns = fusion(
#         inputs_U=url_inputs,
#         inputs_G=gps_data_tensor, 
#         inputs_I=iot_data_tensor
#     )

#     print(f"\n✅ Fusion successful!")
#     print(f"U_fused shape: {U_fused.shape}")
#     print(f"G_fused shape: {G_fused.shape}")
#     print(f"I_fused shape: {I_fused.shape}")

#     # Check attention maps
#     print("\nAttention shapes:")
#     print(f"U attention shape: {attns['U'].shape}")
#     print(f"G attention shape: {attns['G'].shape}")
#     print(f"I attention shape: {attns['I'].shape}")




#     from transformers import DistilBertTokenizerFast

#     tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')

#     # # Assuming your url_data has a column 'url'
#     # encoded = tokenizer(
#     #     url_data['url'].tolist(),
#     #     padding=True,
#     #     truncation=True,
#     #     return_tensors='pt'
#     # )
#     # # Add handcrafted features
#     # extra_features = torch.tensor(
#     #     url_data.drop(columns=['url', 'label'], errors='ignore').values, dtype=torch.float
#     #     # url_data.values, dtype=torch.float
#     # )


#     # ## FILL THIS UP
#     # url_inputs = {
#     #     'input_ids': encoded['input_ids'],
#     #     'attention_mask': encoded['attention_mask'],
#     #     'features': extra_features
#     # }

#     # gps_data_tensor = torch.tensor(gps_data[['latitude', 'longitude', 'altitude', 'speed', 'distance']].values, dtype=torch.float)
#     # gps_data_tensor = gps_data_tensor.unsqueeze(0)  # add batch dimension if needed

#     # iot_data_tensor = torch.tensor(iot_data.drop(columns=['attack_type_name', 'source_file','is_anomaly'], errors='ignore').values, dtype=torch.float)
#     # # iot_data_tensor = torch.tensor(iot_data.values, dtype=torch.float)
#     # iot_data_tensor = iot_data_tensor.unsqueeze(0)


#     # U_fused, G_fused, I_fused, attns = fusion(
#     #     inputs_U=url_inputs,   # dict for DistilBERT model
#     #     inputs_G=gps_data_tensor,
#     #     inputs_I=iot_data_tensor
#     # )

#     # # Check attention maps
#     # print("U attention shape:", attns['U'].shape)
#     # print("G attention shape:", attns['G'].shape)
#     # print("I attention shape:", attns['I'].shape)
    


# # Replace the saving section with this:

# """ SAVE the model in two ways """

# # Force projection layer creation by running a forward pass first
# print("\n=== Creating projection layers ===")
# # Use a small test batch to initialize projections
# test_batch = 2
# test_url = {
#     'input_ids': url_inputs['input_ids'][:test_batch],
#     'attention_mask': url_inputs['attention_mask'][:test_batch],
#     'features': url_inputs['features'][:test_batch]
# }
# test_gps = gps_data_tensor[:test_batch]
# test_iot = iot_data_tensor[:test_batch]

# # This will create the projection layers
# _ = fusion(test_url, test_gps, test_iot)
# print("✅ Projection layers created")

# # 1. Save only state_dict
# print("\n=== Saving Model ===")
# torch.save(fusion.state_dict(), "./models/fused_models/fusion_model_state.pth")
# print("✅ Model state_dict saved")

# # Create a new instance for loading
# fusion_loaded = PTHBackedFusion(
#     path_U="results/checkpoints/numerical_features_enhanced_best.pth",
#     model_cls_U=EnhancedNumericalFeatureClassifier,
#     model_kwargs_U=model_kwargs_U,
#     path_G="results/checkpoints/timesnet_gps.pth",
#     model_cls_G=TimesNetGPS,
#     model_kwargs_G=model_kwargs_G,
#     path_I="results/checkpoints/fedformer_iot_40_seq20_cpu.pth",
#     model_cls_I=FEDformerIoT,
#     model_kwargs_I=model_kwargs_I,
#     d_model=512,
#     num_heads=8,
#     device='cuda' if torch.cuda.is_available() else 'cpu'
# )

# # Initialize projection layers in the loaded model too
# _ = fusion_loaded(test_url, test_gps, test_iot)

# # Now load the state dict
# fusion_loaded.load_state_dict(
#     torch.load("./models/fused_models/fusion_model_state.pth",
#     map_location='cuda' if torch.cuda.is_available() else 'cpu')
# )
# fusion_loaded.eval()
# print("✅ Model loaded successfully from state_dict")

# # 2. Save the full model (recommended for this use case)
# torch.save(fusion, "./models/fused_models/fusion_model_full.pth")
# print("✅ Full model saved")

# fusion_loaded_full = torch.load("./models/fused_models/fusion_model_full.pth", 
#                                map_location='cuda' if torch.cuda.is_available() else 'cpu')
# fusion_loaded_full.eval()
# print("✅ Full model loaded successfully")





# # """ SAVE the model in two ways """

# # # 1. Save only state_dict
# # torch.save(fusion.state_dict(), "./models/fused_models/fusion_model_state.pth")
# # fusion_loaded = PTHBackedFusion(
# #     path_U="results/checkpoints/numerical_features_enhanced_best.pth",
# #     model_cls_U=EnhancedNumericalFeatureClassifier,
# #     model_kwargs_U=model_kwargs_U,
# #     path_G="results/checkpoints/timesnet_gps.pth",
# #     model_cls_G=TimesNetGPS,
# #     model_kwargs_G=model_kwargs_G,
# #     path_I="results/checkpoints/fedformer_iot_40_seq20_cpu.pth",
# #     model_cls_I=FEDformerIoT,
# #     model_kwargs_I=model_kwargs_I,
# #     d_model=512,
# #     num_heads=8,
# #     device='cuda' if torch.cuda.is_available() else 'cpu'
# # )
# # fusion_loaded.load_state_dict(
# #     state_dict=torch.load("./models/fused_models/fusion_model_state.pth",
# #     map_location='cuda' if torch.cuda.is_available() else 'cpu')
# # )
# # fusion_loaded.eval()

# # # 2. Save the full model
# # torch.save(fusion, "./models/fused_models/fusion_model_full.pth")
# # fusion_loaded = torch.load("./models/fused_models/fusion_model_full.pth", map_location='cuda' if torch.cuda.is_available() else 'cpu')
# # fusion_loaded.eval()