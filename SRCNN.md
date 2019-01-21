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


### PSNR
![독수리](https://eandt.theiet.org/media/4951/eagle-example.jpg?anchor=center&mode=crop&width=1200&rnd=131546167640000000)


## 2. Relate Work 
### 2.1 Image Super-Resolution
* [Image prior](https://dsp.stackexchange.com/questions/30875/what-is-an-image-prior)에 따르면 단일 이미지 Super-Resolution(이하 SR)은 4가지 타입으로 분류, 그 중 yang의 논문에서 example-based method가 가장 성능이 좋다고 발표했다.
  * 1.[prediction model](https://searchenterpriseai.techtarget.com/definition/predictive-modeling) : 데이터 마이닝 및  확률을 통해 결과를 예측 하는 프로세스 
  * 2.[edge-based method](https://en.wikipedia.org/wiki/Edge_detection) : 이미지 밝기가 급격하게 변하는 점(edge)들을 통해 이미지를 인식하는 방법
  * 3.[Image statistical method]() : 
  * 4.patch based method(example-based method)  
* example-based method
  * Internal example-based method : [Self-Similarity](https://en.wikipedia.org/wiki/Self-similarity) 특성을 이용하고, 입력 이미지로부터 모범 패치를 생성한다.
  * external example-based method : 외부의 데이터 셋으로부터 저해상도, 고해상도 패치를 통해 mapping을 학습한다.
  * 위 연구들은 저, 고해상도 패치들을 연관시키기 위해 어떻게 compact dictionary 또는 [manifold](https://rosinality.github.io/2017/04/%ED%81%B4%EB%9F%AC%EC%8A%A4%ED%84%B0%EB%A7%81%EA%B3%BC-%EB%A7%A4%EB%8B%88%ED%8F%B4%EB%93%9C/) 공간을 학습하는지, 표현 체계가 그 공간에서 어떻게 수행될 수 있는지에 따라 다양하다.
  * ![manifold](http://res.cloudinary.com/rosinality/image/upload/v1492734059/clustering/cluster5.png)manifold : 유사한 점들이 이루는 클러스터 혹은 그룹을 의미
  * 프리만의 연구에서 dictionary는 저, 고해상도 패치의 쌍으로 표현. 입력 패치의 NN(nearest neighbour)는 저해상도 공간에서 찾을 수 있고 이에 일치하는 고해상도 패치는 재구성에 사용
  * Yang의 연구에서 위의 NN을 sparse-coding으로 진보시킴
  * mapping function : mapping 속도와 정확도를 향상시키기 위해 제안
    * [kernel regression](https://en.wikipedia.org/wiki/Kernel_regression)
    * simple function
    * [random forest](https://ko.wikipedia.org/wiki/%EB%9E%9C%EB%8D%A4_%ED%8F%AC%EB%A0%88%EC%8A%A4%ED%8A%B8)
    * anchored neighborhood regression
  * 대다수의 SR 알고리즘들은 gray-scale 또는 단일 채널 이미지 SR에 초점을 둔다.(SR은 휘도 채널에만 적용)
  * 동시에 모든 채널을 super-resolve하는 시도 또한 있음
### 2.2 CNN
* SRCNN에 사용된 CNN의 특징
  * 강력한 GPU를 통한 효율적인 트레이닝 구현
  * ReLU의 사용
  * 트레이닝을 위한 데이터 셋의 쉬운 접근
### 2.3 Deep learning for Image Restoration
* SRCNN과 연관이 깊은 CNN은 natural image denoising과 removing noisy pattern에 적용되었다.
* 이 논문에서 제안된 SRCNN은 end-to-end mapping을 최적화하며 성능 또한 우수하다.
  ** end-to-end learning : 기존의 학습에 필요한 여러 과정을 생략하고 방대한 데이터를 통하여 학습시켜 결과를 도출하는 것 ![end-to-end](https://user-images.githubusercontent.com/30404630/51465175-b0d67000-1daa-11e9-83b9-69c222cab38f.png)

### 3.1 Formulation
![구조](https://image.slidesharecdn.com/pr12imagesuper-resolutionusingdeepconvolutionalnetworks-170424004350/95/pr12-image-super-resolution-using-deep-convolutional-networks-8-638.jpg?cb=1492995163)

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


### 4.1 Training Data
- Control Variable: Network Settings(f1=9, f2=1, f3=5, n1=64, n2=32)
- Manipulated Variable: Size of Training Data(Different Dataset; 91 images([41], [50]), 395,909 images(ImageNet))
- Validation Set: Set5([2])
- Dependent Variable: PSNR(related to MSE; minimizing MSE is equal to maximizing PSNR)
- Others: 91 images(33, 14, 24,800), ImageNet(33, 33, 5m); (size of training sub-images, stride, total), upscaling factor=3

![fig4](https://user-images.githubusercontent.com/39299372/51464641-5be62a00-1da9-11e9-9c60-29ee0a9a898f.PNG)

### 4.2 Learned Filters for Super-Resolution
- Examples of learned first-layer filters trained on the ImageNet by an upscaling factor 3
- Each learned filter has its specific functionality

![fig5](https://user-images.githubusercontent.com/39299372/51464642-5c7ec080-1da9-11e9-9361-d66ac6671df6.PNG)
- a-e: edge detectors at different directions
- f: texture extractor
- g and h: Laplacian/Gaussian filters

![fig6](https://user-images.githubusercontent.com/39299372/51464643-5c7ec080-1da9-11e9-8728-ad9f284b5bd3.PNG)
- Example feature maps of different layers

### 4.3 Model(Speed) and Performance Trade-offs

#### 4.3.1 Filter number
- Control Variable: else
- Manipulated Variable: number of filters(larger network(n1=128, n2=64), smaller network(n1=32, n2=16))
- Dependent Variable: PSNR, Elapsed Time(sec)
- Training Set: ImageNet
- Validation Set: Set5(with an upscaling factor 3)
![table1](https://user-images.githubusercontent.com/39299372/51464635-5b4d9380-1da9-11e9-8198-731cd7903b2f.PNG)
- adding more filters in a layer brings superior performance
- if fast speed is desired, a small network width is preferred.(still achieving better performance than SCB method)

#### 4.3.2 Filter size
- Control Variable: else
- Manipulated Variable: size of filters
- Dependent Variable: PSNR
- Training Set: ImageNet
- Validation Set: Set5(with an upscaling factor 3)

##### 4.3.2.1 Fixed Second Layer Filter Size
- (9-1-5) -> (11-1-7)
- Reasonably larger filter size could grasp richer structural information, which in turn lead to better results.

##### 4.3.2.2 Larger Second Layer Filter Size
![fig7](https://user-images.githubusercontent.com/39299372/51464644-5d175700-1da9-11e9-988f-91ab18f3cd81.PNG)

- (9-1-5) -> (9-3-5), (9-5-5)
- Utilizing neighborhood information in the mapping stage is beneficial
- The choice of the network scale should always be a trade-off between performance and speed

#### 4.3.3 Number of Layers
- Control Variable: else
- Manipulated Variable: Number of Layers(adding another non-linear mapping layer)
- Dependent Variable: PSNR
- Training Set: ImageNet
- Validation Set: Set5(with an upscaling factor 3)


![fig8](https://user-images.githubusercontent.com/39299372/51464645-5d175700-1da9-11e9-852b-b9d845aecf58.PNG)
- (9-1-5) vs (9-1-1-5)
- (9-3-5) vs (9-3-1-5)
- (9-5-5) vs (9-5-1-5)

![fig9](https://user-images.githubusercontent.com/39299372/51464628-5a1c6680-1da9-11e9-96cf-5751a6636320.PNG)
- (9-1-1-5) vs (9-1-1-1-5)
- (9-3-3-5) vs (9-3-3-3)
- Not "The deeper the better"

### 4.4 Comparisons to State-of-the-Arts
- SRCNN vs state-of-the-art SR methods
- SRCNN(f1=9, f2=5, f3=5, n1=64, n2=32 trained on ImageNet, upscaling factor = {2,3,4})
- SC: Sparse Coding-based Method of Yang et al.
- NE+LLE: Neighbour Embedding + Locally Linear Embedding Method
- ANR: Anchored Neighbourhood Regression method
- A+: Adjusted Anchored Neighbourhood Regression Method
- KK: the method described in [25], which achieves the best performance among external example-based methods
- All images down-sampled using the same bicubic kernel

- Test set: Set5, Set14, and BSE200 (upscaling factor={2,3,4})
- Evaluation Metrics: PSNR, SSIM, IFC(information fidelity criterion), NQM(noise quality measure), WPSNR(weighted peak signal-to-noise ratio), MSSSIM(multi-scale structure similarity index)

#### 4.4.1 Quantitative and qualitative evaluation
![table234](https://user-images.githubusercontent.com/39299372/51464638-5be62a00-1da9-11e9-9834-d3f962b74230.PNG)

![fig10](https://user-images.githubusercontent.com/39299372/51464629-5a1c6680-1da9-11e9-881a-94a082a65470.PNG)
- the SRCNN produces much sharper edges than other approaches without any obvious artifacts across the image.

![fig11](https://user-images.githubusercontent.com/39299372/51464630-5ab4fd00-1da9-11e9-83dc-ced351b2ea74.PNG)
- DNC vs SRCNN

#### 4.4.2 Running Time


![fig12](https://user-images.githubusercontent.com/39299372/51464631-5b4d9380-1da9-11e9-8f96-f2207912188d.PNG)

- SRCNN is always a trade-off between performance and speed
- fastest network in SRCNN is still achieves better performance than the next state-of-the-art method

### 4.5 Experiments on Color Channels

- if super-resolution performance can be improved if we jointly consider all three channels in the process.
- SRCNN is flexible to accept more channels without altering the learning mechanism and network design.
- Transformed the color images into the YCbCr space. (SR algorithm only applied on the Y channel)

#### Implementation details
- Training Set: 91-image dataset
- Test Set: Set5
- Network Setting: c=3(input), f1=9, f2=1, f3=5, n1=64, n2=32, upscaling factor=3
#### Comparisions
- Y only: a single-channel network trained only on the luminance channel. The Cb, Cr channels are upscaled using bicubic interpolation
- YCbCr: training is performed on the three channels of the YCbCr space
- Y pre-train: only use the MSE of the Y channel as the loss to pre-train the network(to guarantee the performance on the Y channel), then employ the MSE of all channels to fine-tune the parameters
- CbCr pre-train: use the MSE of the Cb, Cr channels as the loss to pre-train the network, then fine-tune the parameters on all channels.
- RGB: training is performed on the three channels of the RGB space

![table5](https://user-images.githubusercontent.com/39299372/51464636-5be62a00-1da9-11e9-830f-b6e377d96ee1.PNG)

- If we directly train on the YCbCr channels, the results are even worse than that of bicubic interpolation The training falls into a bad local minimum, due to the inherently different characteristics of the Y and Cb, Cr channels.
- If we pre-train on the Y or Cb, Cr channels, the performance finally improves, but is still not better than "Y only" on the color image. This suggests that the Cb, Cr channels could decrease the performance of the Y channel when training is performed in a unified network.

![fig13](https://user-images.githubusercontent.com/39299372/51464633-5b4d9380-1da9-11e9-9148-cbd37fabdaf1.PNG)
- We observe that the Cb, Cr channels have higher PSNR values for "Y pre-train" than for "CbCr pre-train". The reason lies on the differences between the Cb, Cr channels and the Y channel. the number of activated filters represents that the algorithm is biased to the Y channel.
- Training on the RGB channels achieves the best result on the color image. the RGB channels exhibit high cross-correlation among each other.
- The improvement compared with the single-channel network is not that significant. This indicates that the Cb, Cr channels barely help in improving the performance.

## Further Analyses 
(윤영빈, 이규태)
### 5.1 Learned Filters for Super-resolution
- 트레이닝 과정에서 각각의 필터들은 각자만의 역할(함수)를 특화시키는 쪽으로 학습했다.
- 어떤 필터는 라플라스변환을 사용하고, 어떤 필터는 가우시안함수를, 어떤 필터는 모서리를 서로다른 방향에서 감지하거나, 어떤 필터는 질감을 추출해내는 등의 식이다.
- 또한 필터들 중 일부는 '죽은'필터가 되었는데, 이는 거의 0에 가까운 가중치를 가지게 되었기 때문이다.
- 하지만 충분히 긴 트레이닝 시간이 주어진다면 이러한 죽은 필터들의 패턴도 드러날 수 있다.

### 5.2 Learning Super-resolution from ImageNet
- 더 크고 많은 이미지를 사용해 학습하면 같은 모델이라도 더 높은 성능을 얻을 수 있다.
![이미지넷으로 학습한 경우](https://image.slidesharecdn.com/pr12imagesuper-resolutionusingdeepconvolutionalnetworks-170424004350/95/pr12-image-super-resolution-using-deep-convolutional-networks-10-638.jpg?cb=1492995163)

### 5.3 Filter Number
- 필터 수가 많을수록 고해상도 복원률은 높게 나타나지만, 더 빠른 속도로 복원하기를 원한다면 필터 수를 줄이는 것이 좋다.
- 하지만 두 경우 모두 기존의 SR problem을 해결하는 방법들보다 높은 효율을 보인다.
![필터 수에 따른 PSNR](https://image.slidesharecdn.com/pr12imagesuper-resolutionusingdeepconvolutionalnetworks-170424004350/95/pr12-image-super-resolution-using-deep-convolutional-networks-11-638.jpg?cb=1492995163)

### 5.4 Filter Size
- 필터의 크기가 클수록 주어진 이미지에서 파악할 수 있는 구조적 정보가 많으므로, 더 높은 성능을 보인다.
- 그러나 필터의 크기가 클수록 결과를 얻기 위해 패치들을 배치하는 속도는 낮아진다
![필터 사이즈에 따른 결과](https://image.slidesharecdn.com/pr12imagesuper-resolutionusingdeepconvolutionalnetworks-170424004350/95/pr12-image-super-resolution-using-deep-convolutional-networks-12-638.jpg?cb=1492995163)


- ->모델의 구성은 성능과 속도를 모두 고려한 절충안이 되어야 한다


## Conclusion

- CNN을 이용하여 Single image에 대해서 Super Resolution하는 approach이다.

- Sparse-coding-based와 원리는 비슷하지만 더 나은점이 아래와 같이 존재한다.<br>

1. Low resolution 이미지와 high resolution image 사이의 mapping function을 end-to-end로 학습<br>

2. Sparse-coding based SR이 필요로 했던 복잡한 optimization과 pre/post processing을 많이 줄였다.

- 가벼운 모델 structure를 가지고 기존의 SR methods 대비 SOTA를 이룩했다.

- Filter size, filter 개수를 조절, upscaling factor를 다르게하는 등의 여러 가지 training strategy를 적용하면 성능을 더 높일 수 있을 것이라고 예상된다.

- Image de-blurring, SR+denoising과같은 분야에서도 SRCNN을 이용할 수 있다.