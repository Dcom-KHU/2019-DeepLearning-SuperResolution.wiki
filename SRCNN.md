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
### 2.1 Image Super-Resolution
* Image prior에 따르면 단일 이미지 Super-Resolution(이하 SR)은 4가지 타입으로 분류, 그 중 yang의 논문에서 example-based method가 가장 성능이 좋았다.
    * Image prior : 이미지 처리 문제에서 결과를 향상시키고, 처리 매개 변수를 쉽게 선택하고, 불확정성을 해결하는 이미지 집합에 대한 "사전 정보"이다.
  * 1. prediction model
  * 2. edge-based method
  * 3. Image statistical method
  * 4. patch based method(example-based method) 
* example based method
### 2.2 CNN

### 2.3 Deep learning for Image Restoration
## 3. Convolutional Neural Networks for Super-Resolution 
![Fig3](https://github.com/Dcom-KHU/2019-DeepLearning-SuperResolution/blob/master/images/Fig3.png)
### 3.1 Formulation

- 과정: 패치 추출 및 표현 -> Non-linear mapping -> 복원

 1. 패치 추출 및 표현: F1(Y) = max (0, W1 ∗ Y + B1) (== ReLU(Wx+b))
   * imput image의 한 패치를 n1차원 벡터로 변환
 2. Non-linear mapping: F2(Y) = max (0, W2 ∗ F1(Y) + B2) \n
   *  n1차원의 벡터를 n2차원의 벡터로 변환(레이어 더 많이 쌓기 가능)
 3. 복원: F(Y) = W3 ∗ F2(Y) + B3

### 3.2 Relationship to Sparse-Coding-Based Methods
![sparse_coding](https://github.com/Dcom-KHU/2019-DeepLearning-SuperResolution/blob/master/images/sparse_coding.png)
- X = Da (D=dictionary)
- D와 a는 비지도학습으로 컴퓨터가 자동으로 알아냄
- 알아내는 법 중 하나: a를 고정한 후 D을 추정, D를 고정하고 a를 추정 작업을 반복하며 둘이 가까워질때까지 반복
- D가 있기 때문에 a는 대부분이 0인 희소벡터가 됨
- 그러면 각 a들은 아주 작은 특징을 나타낼 수 있게 됨으로써 이미지를 미세하게 바꿀 수 있고 원하는 작은 특징들만 수정 할 수 있음

 1. n1차원 > n2치원이다.

 2. 마지막 layer의 filter size는 첫 layer보다 작다.(패치의 중앙에 더 의존할 수 있다)

 3. 기본 셋팅: f1 = 9, f2 = 1, f3 = 5, n1 = 64, and n2 = 32
	* n: Non-linear mapping에서 한 레이어의 차원 수
	* f: Convolution filter의 사이즈

### 3.3 Loss Function
![MSELoss](https://github.com/Dcom-KHU/2019-DeepLearning-SuperResolution/blob/master/images/MSELoss.png)
- MSE Loss를 이용한다. PSNR 계산 시 좋은 성능을 보였다. 
![PSNR](https://github.com/Dcom-KHU/2019-DeepLearning-SuperResolution/blob/master/images/PSNR.png)
 * PSNR이란? 
    주로 영상 또는 동영상 손실 압축에서 화질 손실 정보를 평가할때 사용된다.
    최대 신호 대 잡음비는 신호의 전력에 대한 고려 없이 평균 제곱 오차(MSE)를 이용해서 계산 할 수 있다.
    단위는 db이며, **손실이 적을수록 높은 값을 가진다**(분모에 MSE).

## Experiments 
(배준기)

## Further Analyses 
(윤영빈, 이규태)

## Conclusion
(정준현)