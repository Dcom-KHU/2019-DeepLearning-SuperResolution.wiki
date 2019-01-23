ESPCN [paper](https://arxiv.org/pdf/1609.05158.pdf)

## 0. Abstract.
- 최근 DNN 모델들은 SISR에서 좋은 성과를 내었지만 HR(high resolution) 공간에서 SR 연산을 하기 때문에 계산 복잡도가 높다.
- LR(low resolution) 공간에서 특징 맵을 뽑아내는 새로운 CNN을 제안
- 이 CNN은 sub-pixel convolution layer를 도입하여 각 특징 맵을 train할 매우 복잡한 upscaling 필터를 가짐에도 연산량 줄였다. 
  * sub-pixel convolution layer : 최종 LR 특징 맵을 HR output으로 upscale할 upscaling 필터를 학습

## 1. Introduction
- LR을 통해 HR을 복구하는 것은 이미지 프로세싱에 중요한 주제
- SR 문제는 LR 데이터를 HR 데이터의 블러, 다운샘플, 노이즈 버전이라 가정하기 때문에 저주파수 요소에 의해 정확하게 복원이 될 수 있다고 가정
---
- SR의 방법들
  * [Multi-image](http://toodle.cs.huji.ac.il/cs14/file.php/67735/SuperResolution.pdf)
    1. 다수의 LR이미지를 통해 HR이미지를 만듦
    2. 계산량이 많음.
  ![1](https://user-images.githubusercontent.com/30404630/51551792-8ff94200-1eb2-11e9-986c-a4434973c061.png)
  * SISR
    1. 단일의 LR 인스턴스로부터 HR을 복원하기 위해 자연 데이터에 있는 implicit redundancy를 학습
    2. reconstruction solution 공간을 제한하기 위해 제약된 사전 정보가 필요
## 1.1 Related Work
- SISR의 목적 : 단일 LR 이미지로부터 HR이미지를 복구
  * 대표적 방법 : edge-based, image statistics-based, patch-based(example-based) techniques
- 최근 sparse-coding을 활용한 sparsity-based 기술이 각광받지만 비선형 재구성을 통한 희소 제약을 하기 위해 컴퓨팅 연산량이 매우 높음
  * sparse-coding : 어떤 자연 이미지는 변환 영역에서 희소하게 표현되어 있다고 가정(논문 내 설명)
---
- LR과 HR의 이미지 패치의 [비선형 매핑](https://excelsior-cjh.tistory.com/66)을 학습하기 위한 back-propagation 알고리즘을 사용한 SISR 방법
  1. extension of predictable convolution sparse-coding framework : SISR에 기반
  2. multi-layer CNN : 희소 코딩에 영향을 받음
  3. TNRN(multi-stage trainable nonlinear) : weight와 비선형성 훈련이 가능한 CNN의 대안
  4. end-to-end로부터 cascaded sparse coding network 훈련 : 자연 희소 이미지를 활용하기 위해 LISTA(Learning iterative shrinkage and thresholding algorithm)에 영향을 받음
- Neural network를 사용하지 않는 방법
  1. [random forest](https://excelsior-cjh.tistory.com/166?category=918734) : 하나의 특징으로부터 많은 결정트리를 만들어 개별 결정트리의 예측값들 중에서 가장 많은 선택을 받은 클래스(또는 label)로 예측하는 알고리즘(결정트리는 임의성에 의해 서로다른 특징을 지님)
![forest](https://user-images.githubusercontent.com/30404630/51551797-94255f80-1eb2-11e9-99dc-9b6d658bbaf9.png)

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
Method


ISR를 model이 estimate한 HR image라고하고, IHR를 original HR image라고 하고, ILR를 IHR에서 downscale한 image라고 표시하겠다.

IHR에서 ILR로 downscale할 때는 Gaussian filter를 이용하여 blurry하게 만든다음, upscaling ratio r로 downscale을 해준다. 따라서 ILR는 shape H x W x C를 가지게 되고, IHR는 rH x rW x rC를 shape로 가지게 된다.

**- Overall Network Architecture**
![](https://3.bp.blogspot.com/-o1R1Fzg62M8/XEakguRMNeI/AAAAAAAAAQw/6qNitQdOoSci8KesdWTQmiWbAOOOHAF3ACK4BGAYYCw/s1600/Screenshot%2Bfrom%2B2019-01-22%2B14-04-56.png)




위 그림에서 볼 수 있듯, LR 이미지가 upscaling되지 않은채로 network의 input으로 들어간다.

아래의 수식처럼 Convolution layer 2개(hidden layers)를 거쳐서 feature들을 추출해낸 다음, Sub-Pixel Convolution layer에서 HR space로 upscaling해주게 된다.



![](https://3.bp.blogspot.com/-60qKJCxUW1s/XEalKJqW97I/AAAAAAAAAQ8/c9hslGlesJ4V6-YVuyTHrjuTjUAgZxCKwCK4BGAYYCw/s640/Screenshot%2Bfrom%2B2019-01-22%2B14-07-44.png)

**- Transposed Convolutional Layer** (a.k.a. deconvolutions or fractionally strided convolutions)



_어떤 곳에선 deconvolution이라는 이름을 사용하지만 실제론 deconvolution이 아니기 때문에 부적절합니다. 상황을 악화시키기 위해 deconvolution이 존재하지만, 딥러닝 분야에선 흔하지 않습니다. 실제 deconvolution은 convolution의 과정을 되돌립니다. 하나의 convolutional layer에 이미지를 입력한다고 상상해보겠습니다. 이제 출력물을 가져와 블랙 박스에 넣으면 원본 이미지가 다시 나타납니다. 이럴 경우 블랙박스가 deconvolution을 수행한다고 할 수 있습니다. 이 deconvolution이 convolutional layer가 수행하는 것의 수학적 역 연산입니다._

_Transposed Convolution은 deconvolutional layer와 동일한 공간 해상도를 생성하기 점은 유사하지만 실제 수행되는 수학 연산은 다릅니다. Transposed Convolutional layer는 정기적인 convolution을 수행하며 공간의 변화를 되돌립니다._


![](https://4.bp.blogspot.com/-R5yyIow_pDM/XEamLTUGpkI/AAAAAAAAARQ/Ke4HnfwuvUk6CyZtsQqJegCLtxqXhvkyQCK4BGAYYCw/s400/1_BMngs93_rm2_BpJFH2mS0Q.gif)


_2D convolution with no padding, stride of 2 and kernel of 3_

_혼란스러울 수 있으므로 구체적인 예를 보겠습니다. convolution layer에 넣을 5x5 이미지가 있습니다. stride는 2, padding은 없고 kernel은 3x3입니다. 이 결과는 2x2 이미지가 생성됩니다._

_이 과정을 되돌리고 싶다면, 역 수학 연산을 위해 input의 각 픽셀으로부터 9개의 값을 뽑아야 합니다. 그 후에 우리는 stride가 2인 출력 이미지를 지나갑니다. 이 방법이 deconvolution입니다_


![](https://1.bp.blogspot.com/-cvFPgiZhAoE/XEamWitWeLI/AAAAAAAAARg/6mJ-FoqMNeokHdzEjOgyt4QTXny_ccKvACK4BGAYYCw/s320/1_Lpn4nag_KRMfGkx1k6bV-g.gif)


_Transposed 2D convolution with no padding, stride of 2 and kernel of 3_

 >출처 : https://zzsza.github.io/data/2018/02/23/introduction-convolution/



**- Efficient sub-pixel convolution layer**



LR feature maps로 부터 HR image를 만들어내는 layer. 각 feature map마다 upscaling filter가 존재한다.
![](https://3.bp.blogspot.com/-pqht-rN_D90/XEau1p8UVBI/AAAAAAAAAR0/wLFyML-eWPE7o_LcNJLtT4wmxKxfTJi_gCK4BGAYYCw/s640/Screenshot%2Bfrom%2B2019-01-22%2B14-48-59.png)


위의 수식에서 PS가 Efficient sub-pixel convolution layer를 의미한다. 즉 , Convolution layer를 거쳐 나온 feature maps를 periodic shuffling operator를 통해 tensor를 재배치한다는 의미이다. PS를 거치기 전에는 shape이 H x W x (C x r x r) 이었다가, PS를 거친 후 shape이 rH x rW x C로 변하게 된다.

 구체적으로, PS 변환은 아래와 같은 수식에 의해 이루어진다.

![](https://4.bp.blogspot.com/-8qe0iKau0Zk/XEawDcPWZmI/AAAAAAAAASA/sTaIR3PVjQUtSCUfUAYZNXazdSz55VpVACK4BGAYYCw/s640/Screenshot%2Bfrom%2B2019-01-22%2B14-54-12.png)

overall architecture 그림을 참고하면서 C = 1, c = 0, r = 3 인 상황에서

1) x = 0, y = 0, c = 0 를 대입하면, PS(T)0,0,0 = T0,0,0

2) x = 1, y = 0, c = 0 를 대입하면, PS(T)1,0,0 = T0,0,1

3) x = 4, y = 0, c = 0 를 대입하면, PS(T)4,0,0 = T1,0,0



이런식으로 값을 대입해보면서 그림을 참고하면, 어떻게 재배치가 되는것인지 이해하기 수월하다.





**- MSE Loss**


training을 위해서, 아래의 수식과 같이 MSE loss를 사용하였다.

![](https://2.bp.blogspot.com/-MtyU47yYKfo/XEayPMSNxnI/AAAAAAAAASM/zpL7VoYphLQWVFEnw1tk9jTqaLkGESRBwCK4BGAYYCw/s640/Screenshot%2Bfrom%2B2019-01-22%2B15-03-07.png)



즉, LR image를 input으로 넣고, convolution layer -> PS layer를 거쳐서 나온 output을 HR image에 대해서 pixel-wise mean square를 적용한 것이다.



## 3. Experiments
* 사용한 데이터셋들과 성능 점수, 실행 시간 등은 해당 링크에서 다운 받을 수 있다. (207MB, 논문 링크 참조)

### 3.1
* YCbCr에서 휘도 사용
***
* 이미지 평가
***
 1.  Timofte 데이터 셋
* * 트레이닝 이미지: 91장
* * 테스트 이미지: Set5, Set14 (5, 14장 이미지)
***
 2. The Berkeley segmentation 데이터셋
 * *  테스트 이미지: BSD300, BSD500 (100, 200장 이미지), 136장 텍스쳐 이미지
***
최종모델
 * * ImageNet
***
* 비디오 평가
***
 1. Xiph database2
* *   1920x1080인 10초짜리 8개 HD 영상
***
 2. Ultra Video Group
 * *  1920x1080인 5초짜리 7개 영상
***
### 3.2
***
* l = 3 -> 3개층짜리 네트워크
* (f1; n1) = (5; 64) -> 5x5 필터로 64개 채널(필터 개수 64개)
* (f2; n2) = (3; 32) -> 3x3 필터로 32개 채널(필터 개수 32개)
* f3 = 3 -> 3x3 필터로 1개 채널(필터 개수 1개)
***
* 파라미터의 영감은 SRCNN의 9-5-5모델에서 받음

* sub-image -> 17r x 17r (r=업스케일링 계수)

* 고해상도 이미지를 서브이미지로 짜르며 가우시안 필터로 blur를 줘서 저해상도로 만듦

* 사진을 자를때 픽셀이 겹치지 않게 하고 relu 대신 tanh 사용
***
* 100 epoch 후에 진전이 없으면 중단
* 초기학습 속도 = 0.01
* 최종 학습 속도 = 0.0001
* 학습속도는 비용함수의 개선이 임계치보다 작으면 업데이트 됨
***
* K2 GPU에서 3시간, 3배 업스케일된 ImageNet에서 7일 소요
* PSNR을 척도로 사용

### 3.3 Image super-resolution results
#### 3.3.1 Benefits of the sub-pixel convolution layer
---
##### positive effect of the sub-pixel convolution layer
- comparing against SRCNN's standard 9-1-5 model
- using relu as the activation function
- using 91 images and images from ImageNet as training set
![tab1](https://user-images.githubusercontent.com/39299372/51521444-fb6af180-1e69-11e9-8371-e98ab61bf999.PNG)
- Training with more images using ESPCN has a far more significant impact on PSNR compared to SRCNN with similar number of parameters
---
![fig3](https://user-images.githubusercontent.com/39299372/51521437-fad25b00-1e69-11e9-8bad-da6305a95e9e.PNG)
![fig4](https://user-images.githubusercontent.com/39299372/51521438-fad25b00-1e69-11e9-94f9-6ba13890505d.PNG)
- visualized weights of ESPCN model against SRCNN 9-5-5 model (ImageNet)
- the first and last layer filters have a strong similarity to designed features including the log-Gabor filters, wavelets, and Haar features
- despite each filter is independent in LR space, ESPCN's independent filters is actually smooth in the HR space after PS
- compared to SRCNN's last layer filters, ESPCN's final layer filters has complex patterns for different feature maps, it also has much richer and more meaningful representations
---
##### positive effect of tanh activation function
![tab2](https://user-images.githubusercontent.com/39299372/51521445-fc038800-1e69-11e9-963a-3d16ebe927e6.PNG)
- tanh function performs better for SISR compared to relu
---
#### 3.3.2 Comparision to the state-of-the-art
- ESPCN vs SRCNN(9-5-5) vs TNRD(7x75 stages)
![fig5](https://user-images.githubusercontent.com/39299372/51521441-fb6af180-1e69-11e9-8a37-6ac809a16f7e.PNG)
![fig6](https://user-images.githubusercontent.com/39299372/51521442-fb6af180-1e69-11e9-8890-b4b52a38a19a.PNG)
- Visual comparisions
- the CNN methods create a much sharper and higher contrast images, ESPCN provides noticeably improvement over SRCNN
---
### 3.4 Video super-resolution results
- ESPCN vs single frame bicubic interpolation vs SRCNN(9-5-5)
- Xiph database, Ultra Video Group database
- ESPCN is the fastest
![tab3](https://user-images.githubusercontent.com/39299372/51521446-fc038800-1e69-11e9-8ab9-871dd910e891.PNG)
![tab4](https://user-images.githubusercontent.com/39299372/51521448-fc038800-1e69-11e9-9e76-1d73414d973e.PNG)
- improvement is more significant than the results on the image data
---
### 3.5 Run time evaluations
![fig2](https://user-images.githubusercontent.com/39299372/51521436-fad25b00-1e69-11e9-9b4e-1b3a12687023.PNG)
- Set14, upscale factor=3
- ESPCN runs a magnitude faster than the fastest methods published so far
- Compared to SRCNN 9-5-5 ImageNet model, number of convolution required is r * r smaller
- the number of total parameters of the model is 2.5 times smaller
- thus the total complexity is 2.5 * r * r times lower
---
#### run time evaluation on videos
- Xiph, Ultra video Group database
- When upscale factor=3, SRCNN 9-5-5 ImageNet takes 0.435s per frame, ESPCN takes only 0.038s per frame
- When upscale factor=4, SRCNN takes 0.434s per frame, ESPCN takes only 0.029s per frame
---
## 4. Conclusion
(윤영빈)
- 첫번째 레이어에서 non-adaptive upscaling한 모델이 adaptive scaling한 모델과 비교해 upscaling for single image super resolution에 대해 성능이 더 낮고, 계산 복잡도가 높음
- 이를 해결하기 위해 HR space대신 LR space에서 feature들을 추출하는것이 낫다.
- 또한 LR space를 이용하기 위해 sub-pixel convolution layer를 사용하는 것이 좋은데, 이는 LR데이터를 계산량을 거의 늘리지 않고 HR space에서 super-resolving할 수 있도록 한다.

- 결국 기존의 CNN방식과 비교해 속도와 성능 모두 향상되었으며(시간 10배 빨라짐, img+0.15dB, vid+0.39dB), 단일 GPU로도 실시간 SR HD영상을 만들 수 있게 됨

## 5. Future work
- 비디오 정보를 처리할 때 보통 하나의 장면은 인접한 프레임과 비슷한 정보들을 가지고 있지만, 장면이 바뀌거나 갑자기 물체가 나타나고 사라지는 장면에서는 그렇지 않다.
- 이러한 장면들은 학습시 추가적인 중복 데이터들을 만들어낸다
- Spatio-temporal network는 비디오의 시간정보를 활용해 사람의 행동을 인지하는데 널리 사용된다.
- -> 앞으로, ESPCN을 spatio temporal network로 확장해서 [3D convolution](https://jay.tech.blog/2017/02/02/3d-convolutional-networks/)을 사용해 여러 인접한 프레임들로부터 하나의 프레임을 SR할것이다

## ETC. 각자의 생각
- SR분야가 구현, 테스트 시 데이터셋 구하기(만들기)가 쉽다는 점이 매력적이다. 하지만 내가 구현할 땐 어려울 것 같다^^
- (이규태)
- (윤준현) : 기존의 CNN 기반의 SR 방법들과는 달리 LR 공간에서 SR 연산을 한 것이 새로웠다. 구현을 통해 구체적으로 어떻게 작용하는지 알고 싶어졌다. PS 연산에 대하여 이해가 가지 않는 부분이 있다.
- 얼른 구현해보고 싶다 ^^
- CNN Based SR methods의 공통적인 문제점이었던 HR space를 network의 input으로 하는 점을 면밀히 지켜보고 이를 해결했다는 점이 인상적이었으며 Methods 부분에서 train data에 대해서 preshuffle을 통해 속도를 더 빠르게할 수 있다는 데 이해가 잘 안된다.
- 구현해보면서 확실히 정립시켜야겠다. 3D convolution에 대해서는 더 찾아봐야겠다
- (신은섭) 이미지를 확대해가면서 생기는 Computational Cost를 줄이는 방법이 참신했다.