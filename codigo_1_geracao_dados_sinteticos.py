"""
Gerador de Dados Artificiais de Imagens
Autor: Prof. Dr. Bruno Duarte Gomes
Disciplina: IA Generativa (PPGEE0248) - UFPA

Gera dataset sintético de 1000 imagens 16x16 pixels
com três formas geométricas: círculos, quadrados e triângulos.
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle
from typing import Tuple
import os

# Hiperparâmetros
IMG_SIZE = 16
NUM_SAMPLES = 1000
NOISE_LEVEL = 0.1
RANDOM_SEED = 42


class SyntheticImageGenerator:
    """Gera imagens sintéticas com formas geométricas."""
    
    def __init__(self, img_size: int = 16, noise_level: float = 0.1):
        self.img_size = img_size
        self.noise_level = noise_level
    
    def _add_noise(self, image: np.ndarray) -> np.ndarray:
        """Adiciona ruído gaussiano e normaliza para [0, 1]."""
        noise = np.random.normal(0, self.noise_level, image.shape)
        return np.clip(image + noise, 0, 1)
    
    def generate_circle(self) -> np.ndarray:
        """Gera imagem com círculo centralizado."""
        image = np.zeros((self.img_size, self.img_size))
        center = self.img_size // 2
        radius = self.img_size // 3
        y, x = np.ogrid[:self.img_size, :self.img_size]
        mask = (x - center)**2 + (y - center)**2 <= radius**2
        image[mask] = 1.0
        return self._add_noise(image)
    
    def generate_square(self) -> np.ndarray:
        """Gera imagem com quadrado centralizado."""
        image = np.zeros((self.img_size, self.img_size))
        margin = self.img_size // 4
        image[margin:-margin, margin:-margin] = 1.0
        return self._add_noise(image)
    
    def generate_triangle(self) -> np.ndarray:
        """Gera imagem com triângulo centralizado."""
        image = np.zeros((self.img_size, self.img_size))
        for i in range(self.img_size):
            for j in range(self.img_size):
                x = 2 * j / self.img_size - 1
                y = 2 * i / self.img_size - 1
                if y > -0.5 and y < 0.5 + 0.866 * x and y < 0.5 - 0.866 * x:
                    image[i, j] = 1.0
        return self._add_noise(image)
    
    def generate_dataset(self, num_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """Gera dataset completo distribuindo amostras entre as 3 formas."""
        images = []
        labels = []
        
        samples_per_class = num_samples // 3
        remainder = num_samples % 3
        
        samples_circle = samples_per_class + (1 if remainder > 0 else 0)
        samples_square = samples_per_class + (1 if remainder > 1 else 0)
        samples_triangle = samples_per_class
        
        print(f"Gerando {samples_circle} círculos...")
        for _ in range(samples_circle):
            images.append(self.generate_circle())
            labels.append(0)
        
        print(f"Gerando {samples_square} quadrados...")
        for _ in range(samples_square):
            images.append(self.generate_square())
            labels.append(1)
        
        print(f"Gerando {samples_triangle} triângulos...")
        for _ in range(samples_triangle):
            images.append(self.generate_triangle())
            labels.append(2)
        
        images = np.array(images)
        labels = np.array(labels)
        images = images[..., np.newaxis]
        
        # Embaralha os dados
        actual_num_samples = len(images)
        indices = np.random.permutation(actual_num_samples)
        images = images[indices]
        labels = labels[indices]
        
        return images, labels


def visualize_samples(images: np.ndarray, labels: np.ndarray, num_samples: int = 9):
    """Visualiza amostras do dataset."""
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    fig.suptitle('Amostras do Dataset Sintético', fontsize=16)
    class_names = ['Círculo', 'Quadrado', 'Triângulo']
    
    for i, ax in enumerate(axes.flat):
        if i < num_samples:
            ax.imshow(images[i].squeeze(), cmap='gray')
            ax.set_title(f'Classe: {class_names[labels[i]]}')
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('dataset_samples.png', dpi=150, bbox_inches='tight')
    print("\nVisualizações salvas em 'dataset_samples.png'")
    plt.close()


def save_dataset(images: np.ndarray, labels: np.ndarray, filename: str = 'synthetic_dataset.pkl'):
    """Salva o dataset em arquivo pickle."""
    dataset = {
        'images': images,
        'labels': labels,
        'img_size': images.shape[1],
        'num_samples': len(images)
    }
    
    with open(filename, 'wb') as f:
        pickle.dump(dataset, f)
    
    print(f"\nDataset salvo em '{filename}'")
    print(f"Forma das imagens: {images.shape}")


def main():
    """Função principal."""
    print("="*80)
    print("GERADOR DE DADOS SINTÉTICOS PARA TREINAMENTO DE GANs")
    print("="*80)
    
    np.random.seed(RANDOM_SEED)
    generator = SyntheticImageGenerator(img_size=IMG_SIZE, noise_level=NOISE_LEVEL)
    
    print(f"\nGerando dataset com {NUM_SAMPLES} amostras...")
    images, labels = generator.generate_dataset(NUM_SAMPLES)
    
    print("\nVisualizando amostras...")
    visualize_samples(images, labels)
    
    save_dataset(images, labels)
    
    print("\n" + "="*80)
    print("ESTATÍSTICAS DO DATASET")
    print("="*80)
    print(f"Total de amostras: {len(images)}")
    for i, class_name in enumerate(['Círculo', 'Quadrado', 'Triângulo']):
        count = np.sum(labels == i)
        print(f"  {class_name}: {count}")
    print("="*80)


if __name__ == "__main__":
    main()
