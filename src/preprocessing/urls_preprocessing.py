# import pandas as pd
# from urllib.parse import urlparse
# import os

# # File path
# url_file = r"C:\Users\fanne\Desktop\Multimodal Threat Detection\data\urls\malicious_phish.csv"

# # Check if file exists
# if not os.path.exists(url_file):
#     raise FileNotFoundError(f"File not found: {url_file}")

# # Load dataset
# url_df = pd.read_csv(url_file)
# print(f"Original data shape: {url_df.shape}")
# print(f"Columns: {list(url_df.columns)}")
# print(f"Label distribution:\n{url_df['type'].value_counts()}")

# def extract_features(url):
#     features = {}
#     parsed = urlparse(url)
#     features['url_length'] = len(url)
#     features['num_dots'] = url.count('.')
#     features['num_slashes'] = url.count('/')
#     features['num_digits'] = sum(c.isdigit() for c in url)
#     features['has_https'] = 1 if parsed.scheme == 'https' else 0
#     features['num_special_chars'] = sum(url.count(c) for c in ['@','-','?','=', '&'])
    
#     # Domain features
#     domain_parts = parsed.netloc.split('.')
#     features['domain_length'] = len(parsed.netloc)
#     features['num_subdomains'] = len(domain_parts) - 2 if len(domain_parts) > 2 else 0
#     features['tld'] = domain_parts[-1] if len(domain_parts) > 1 else 'unknown'
    
#     return features

# # Apply feature extraction
# print("Extracting features from URLs...")
# features_df = url_df['url'].apply(extract_features).apply(pd.Series)

# # Simplify TLD encoding (map to most common)
# top_tlds = features_df['tld'].value_counts().nlargest(10).index  # top 10 TLDs
# features_df['tld'] = features_df['tld'].apply(lambda x: x if x in top_tlds else 'other')

# # Encode TLD as integer labels
# tld_mapping = {tld: idx for idx, tld in enumerate(features_df['tld'].unique())}
# features_df['tld_encoded'] = features_df['tld'].map(tld_mapping)
# features_df = features_df.drop(columns=['tld'])  # drop text column

# # Encode labels
# label_mapping = {'benign':0, 'phishing':1, 'malware':2, 'defacement':3}
# features_df['label'] = url_df['type'].map(label_mapping)

# # ADD THE ORIGINAL URL COLUMN
# features_df['url'] = url_df['url']

# # Reorder columns to have url first
# columns = ['url'] + [col for col in features_df.columns if col != 'url' and col != 'label'] + ['label']
# features_df = features_df[columns]

# # Save features
# output_path = r"C:\Users\fanne\Desktop\Multimodal Threat Detection\data\urls_preprocessed\urls_features.csv"
# os.makedirs(os.path.dirname(output_path), exist_ok=True)
# features_df.to_csv(output_path, index=False)

# print(f"✅ URL features saved at: {output_path}")
# print(f"Final data shape: {features_df.shape}")
# print(f"Final columns: {list(features_df.columns)}")
# print(f"Final label distribution:\n{features_df['label'].value_counts()}")













import pandas as pd
from urllib.parse import urlparse, parse_qs
import re
import os
import math
from tld import get_tld
import numpy as np
import hashlib

# File path
url_file = r"C:\Users\fanne\Desktop\Multimodal Threat Detection\data\urls\malicious_phish.csv"

# Load dataset
url_df = pd.read_csv(url_file)
print(f"Original data shape: {url_df.shape}")
print(f"Label distribution:\n{url_df['type'].value_counts()}")

def calculate_entropy(text):
    """Calculate Shannon entropy of text"""
    if len(text) == 0:
        return 0
    entropy = 0
    for x in range(256):
        p_x = text.count(chr(x)) / len(text)
        if p_x > 0:
            entropy += - p_x * math.log2(p_x)
    return entropy

def extract_ultimate_features(url):
    features = {}
    parsed = urlparse(url)
    
    # ==================== BASIC FEATURES ====================
    features['url_length'] = len(url)
    features['num_dots'] = url.count('.')
    features['num_slashes'] = url.count('/')
    features['num_digits'] = sum(c.isdigit() for c in url)
    features['has_https'] = 1 if parsed.scheme == 'https' else 0
    features['num_special_chars'] = sum(url.count(c) for c in ['@','-','?','=', '&', '%', '_', '+'])
    
    # ==================== DOMAIN FEATURES ====================
    domain_parts = parsed.netloc.split('.')
    features['domain_length'] = len(parsed.netloc)
    features['num_subdomains'] = len(domain_parts) - 2 if len(domain_parts) > 2 else 0
    
    # ==================== ADVANCED FEATURES ====================
    features['digit_ratio'] = features['num_digits'] / len(url) if len(url) > 0 else 0
    features['special_char_ratio'] = features['num_special_chars'] / len(url) if len(url) > 0 else 0
    features['dot_slash_ratio'] = (features['num_dots'] + features['num_slashes']) / len(url) if len(url) > 0 else 0
    
    # ==================== SECURITY FEATURES ====================
    features['has_ip'] = 1 if re.match(r'\d+\.\d+\.\d+\.\d+', parsed.netloc) else 0
    features['num_params'] = len(parse_qs(parsed.query))
    features['path_length'] = len(parsed.path)
    features['query_length'] = len(parsed.query)
    features['has_port'] = 1 if ':' in parsed.netloc else 0
    features['is_encoded'] = 1 if '%' in url else 0
    
    # ==================== CHARACTER ANALYSIS ====================
    features['letter_ratio'] = sum(c.isalpha() for c in url) / len(url) if len(url) > 0 else 0
    features['upper_lower_ratio'] = sum(c.isupper() for c in url) / max(1, sum(c.islower() for c in url))
    features['entropy'] = calculate_entropy(url)
    
    # ==================== URL STRUCTURE FEATURES ====================
    features['is_shortened'] = 1 if any(service in url for service in 
                                      ['bit.ly', 'goo.gl', 'tinyurl', 't.co', 'ow.ly', 'is.gd']) else 0
    features['has_at_symbol'] = 1 if '@' in url else 0
    features['has_double_slash'] = 1 if '//' in url[7:] else 0  # After http://
    
    # ==================== ADVANCED DOMAIN ANALYSIS ====================
    try:
        tld_info = get_tld(url, as_object=True, fail_silently=True)
        features['tld'] = tld_info.tld if tld_info else 'unknown'
        features['is_popular_tld'] = 1 if features['tld'] in ['com', 'org', 'net', 'edu', 'gov'] else 0
    except:
        features['tld'] = 'unknown'
        features['is_popular_tld'] = 0
    
    # ==================== CONTENT ANALYSIS FEATURES ====================
    features['num_hyphens'] = url.count('-')
    features['num_underscores'] = url.count('_')
    features['num_equals'] = url.count('=')
    features['num_ampersands'] = url.count('&')
    
    # ==================== PATTERN RECOGNITION FEATURES ====================
    features['has_suspicious_pattern'] = 1 if re.search(r'\d{5,}', url) or re.search(r'[a-z]{10,}', url) else 0
    features['is_hex_encoded'] = 1 if re.search(r'%[0-9a-fA-F]{2}', url) else 0
    
    # ==================== LEXICAL FEATURES ====================
    features['avg_word_length'] = np.mean([len(word) for word in re.findall(r'[a-zA-Z]+', url)]) if re.findall(r'[a-zA-Z]+', url) else 0
    features['num_words'] = len(re.findall(r'[a-zA-Z]+', url))
    
    # ==================== UNIQUENESS FEATURES ====================
    features['url_hash'] = int(hashlib.md5(url.encode()).hexdigest()[:8], 16) % 10000
    
    return features

# Apply ULTIMATE feature extraction
print("Extracting ULTIMATE features from URLs...")
features_df = url_df['url'].apply(extract_ultimate_features).apply(pd.Series)

# Simplify TLD encoding
top_tlds = features_df['tld'].value_counts().nlargest(20).index
features_df['tld'] = features_df['tld'].apply(lambda x: x if x in top_tlds else 'other')

# Encode TLD as integer labels
tld_mapping = {tld: idx for idx, tld in enumerate(features_df['tld'].unique())}
features_df['tld_encoded'] = features_df['tld'].map(tld_mapping)
features_df = features_df.drop(columns=['tld'])

# Encode labels
label_mapping = {'benign':0, 'phishing':1, 'malware':2, 'defacement':3}
features_df['label'] = url_df['type'].map(label_mapping)

# Add original URL
features_df['url'] = url_df['url']

# Handle NaN values
features_df = features_df.fillna(0)

# Remove infinite values
features_df = features_df.replace([np.inf, -np.inf], 0)

# Reorder columns
columns = ['url'] + [col for col in features_df.columns if col != 'url' and col != 'label'] + ['label']
features_df = features_df[columns]

# Save ULTIMATE features
output_path = r"C:\Users\fanne\Desktop\Multimodal Threat Detection\data\urls_preprocessed\urls_features_ultimate.csv"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
features_df.to_csv(output_path, index=False)

print(f"✅ ULTIMATE URL features saved at: {output_path}")
print(f"Final data shape: {features_df.shape}")
print(f"Number of ULTIMATE features: {len(features_df.columns) - 2}")
print(f"Final label distribution:\n{features_df['label'].value_counts()}")