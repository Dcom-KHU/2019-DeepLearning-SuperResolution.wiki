## Learning a Deep Convolutional Network for Image Super-Resolution
SRCNN [(paper)](http://mmlab.ie.cuhk.edu.hk/projects/SRCNN.html)

## Abstract


## 1. Introduction 

- SR problem은 저해상도 이미지를 고해상도 이미지로 복원하는 문제로, 주어진 입력에 대해 여러개의 결과가 나올 수 있음.
- sparse coding based기법은 SR problem을 해결하는 대표적인 방법중 하나임.
- 이는 이미지에서 찾을 수 있는 적은 feature만으로 필요한 정보를 찾아내는 방식이다.
- convolution layer에서 patch들을 잘라냄 -> low-resolution dictionary로 전달됨 -> sparse coefficient를 찾아 high-resolution dictionary로 넘김 -> 고해상도 패치들을 재구성해서 결과를 얻음


![sparse?](https://t1.daumcdn.net/cfile/tistory/99BE5F3359F6D0932F)
- [sparse coding?](http://www.navisphere.net/4127/ufldl-tutorial-18-unsupervised-learning-sparse-coding/) 
- [spase dictionary learning](https://bskyvision.com/177)
- SRCNN의 구조는 단순하지만 여타 example based방법과 비교해 우수한 성능을 보여준다.
- 적당한 수의 레이어로 구성되어있기 때문에 CPU로도 충분한 속도를 얻어낼 수 있다.
- 더 큰 데이더셋과 깊은 모델을 사용할 경우 고해상도 복원률을 높일 수 있다.
- 모델은 저해상도와 고해상도 이미지 사이의 매핑을 직접 학습하며, 최적화 이외의 전/후처리는 거의 하지 않는다.

## 2. Relate Work 
(윤준현)

## 3. Convolutional Neural Networks for Super-Resolution 
(김한주)
### 3.1 Formulation

### 3.2 Relationship to Sparse-Coding-Based Methods

### 3.3 Loss Function

## Experiments 
(배준기)

## Further Analyses 
(윤영빈, 이규태)

## Conclusion
(정준현)