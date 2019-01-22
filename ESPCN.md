ESPCN [paper](https://arxiv.org/pdf/1609.05158.pdf)

## Abstract.
- 최근 DNN 모델들이 SISR에서 좋은 성과를 냄.
- 그런데 이 모델들은 HR(high resolution) 공간에서 SR 연산을 하기 때문에 계산 복잡도 높다.
- LR(low resolution) 공간에서 특징 맵을 뽑아내는 새로운 CNN을 제안
- 이 CNN은 sub-pixel convolution layer를 도입하여 각 특징 맵을 train할 매우 복잡한 upscaling 필터를 가짐에도 연산량 줄였다. 
  * sub-pixel convolution layer : 최종 LR 특징 맵을 HR output으로 upscale할 upscaling 필터를 학습

## 1. Introduction
## 1.1
(윤준현)
## 1.2 Motivations and contributions
- 효율적인 알고리즘을 위해, 계산량과 메모리 사용량은 매우 중요하다. 
- 비선형 관계를 학습하기 위한 딥러닝 모델은 기존의 사람이 디자인한 모델보다 매우 좋은 성능을 보여주고있다.  
---
- 기존의 방법들은 입력 이미지를 중간층에서 순차적으로 확대시키거나, 제일 처음 층에서 확대를 시키는데 이 방법은 몇 가지 문제점이 있다.
  1. 이미지 향상전에 크기를 키우는 것은 계산적인 측면에서 많은 비용이든다.
  2. 일반적으로 이미지를 키우는데 interpolation(bicubic)을 사용하는데, interpolation 방법은 어떤 추가적인 정보도 가지고있지 않다.
---
- 이 논문에서는 기존의 방법들과 달리 오직 마지막 레이어에서만 LR을 HR로 변환하는 방법을 설명한다.
- 이를 위해 추가한 `sub-pixel convolution` layer를 소개한다.
---
- 이 논문의 컨트리뷰션은 다음과 같다.
  1. 이미지 확대를 제일 마지막 층에서만 하여, 효율적인(메모리, 계산량) 알고리즘이다.
  2. 하나의 upscale filter를 사용하는 것이 아니라 각 층마다 학습된다. 명시적인 interpolation을 사용하지 않는다. 즉, 네트워크가 암시적으로 학습한다. 이를 통해 재구성 정확도가 향상된 것을 알 수 있다.

## 2. Method
(정준현)

## 3. Experiments
(김한주)
### 3.1
(김한주)
### 3.2
(김한주)

### 3.3
(배준기)
### 3.4
(배준기)
### 3.5
(배준기)

## 4. Conclusion
(윤영빈)

## 5. Future work
(윤영빈)

## ETC. 각자의 생각
- (김한주) 
- (이규태)
- (윤준현)
- (배준기)
- (정준현)
- (윤영빈)
- (신은섭)