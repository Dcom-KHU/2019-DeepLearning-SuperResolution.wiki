VDSR [paper](https://cv.snu.ac.kr/research/VDSR/)

## Abstract.
- VDSR은 image-net 분류에 사용된 vgg-net에 영감을 받아 깊은 CNN을 사용(20 weight layer).
- 작은 필터를 깊은 네트워크에서 연속적으로 많이 거치면서 효율적으로 유의미한 정보 추출 가능
- VDSR은 deep network의 복잡한 계산 문제를 residual learning으로 해결
- learning rate를 올려 학습 속도를 높임.
- VDSR은 이전의 방법보다 정확도와 선명도가 높음.

## 1. Introduction
(김한주)
 - SISR은 보안, 감시영상, 의료영상 등 컴퓨터 비전 분야에서 널리 쓰인다.
 - 초기에는 바이큐빅보간, Lanczos 리샘플링이 쓰였다.
    - Lanczos 리샘플링: 이산적인 값들 사이를 부드러운 곡선으로 메꿔주는 알고리즘
![Lanczos](https://github.com/Dcom-KHU/2019-DeepLearning-SuperResolution/blob/master/images/%EB%9E%80%EC%B4%88%EC%8A%A4.JPG)

 - 현재(논문 발표 당시)의 학습은 LR에서 HR로의 매핑을 학습했다.
 - SRCNN은 SR에서 end-to-end 학습이 가능함을 보여주었고 성능이 좋다.
 - 하지만 SRCNN의 한계
    - 작은 이미지 영역의 상황에 의존한다.
    - 학습속도가 너무 느리다.
    - 네트워크가 단일 규모로만 작동한다.(각각의 layer는 자기의 역할이 특화되는 쪽으로 학습된다.)
 - VDSR은 매우 큰 이미지 영역에 적용할 수 있다.
 - upscale factor가 클 경우 작은 패치에 포함된 정보로는 복원하기에 충분하지 않다.
    - VDSR은 큰 Receptive 필드를 사용해서 큰 이미지의 지역성(context)을 고려한다.
![Receptive Field](https://github.com/Dcom-KHU/2019-DeepLearning-SuperResolution/blob/master/images/receptive_field.JPG)
    - Receptive Field: 필터가 한번에 보는 영역, 클수록 전체적인 관점에서 학습되므로 성능이 좋다.
    - 필터를 크게하면 Receptive Field도 커지지만 계산량이 많아진다. zero padding을 추가가면 계산량 증가 없이 Receptive 필드가 커진다.
 - residual-learning: LR와 HR은 동일한 정보를 상당부분 공유하므로 그 차이를 학습하여 학습 속도를 높였다.
    - 학습속도가 SRCNN보다 104배 빠르다.
 - upscale factor에 종속적인 모델은 실제 사용자에게 비실용적이다.
    - 따라서 우리는 하나의 모델로 어떤 scale factor값도 SR할 수 있다.(multi-scale)

**- 요약 - VDSR은 SR도 정확하고, 학습속도도 빠르고, multi-scale도 가능하다.**

![VDSR](https://github.com/Dcom-KHU/2019-DeepLearning-SuperResolution/blob/master/images/VDSR_graph.JPG)


## 2. Related Work
(배준기)
---
- Comparing SRCNN with VDSR
---
### 2.1 Convolutional Network for Image SR
#### For Training
- SRCNN: directly models high-resolution images.
- VDSR: directly models residual images.
---
#### Scale
- SRCNN: is trained for a single scale factor and is supposed to work only with the specified scale.
- VDSR: a single network to handle multiple scale.
---
#### Minor differences
---
###### Output size
- SRCNN: the output size is smaller than the input size.
- VDSR: the output size is equal to the input size.
---
###### Learning rate
- SRCNN: uses different learning rates for different layers.(0.0001 for l1 l2, 0.00001 for l3)
- VDSR: uses the same learning rates for all layers.
## 3. Proposed Method
### 3.1 Proposed Network
![constructure](https://user-images.githubusercontent.com/30404630/51880399-75473180-23ba-11e9-97c8-0a7868c11424.png)
- 첫번째와 마지막 레이어를 제외하고 d레이어를 사용(3 * 3 spatial region을 연산하는 64개 채널 : 3 * 3 *64) 
- 첫번째 레이어는 입력 이미지 연산, 마지막 레이어는 이미지 재구성에 사용(3 * 3 * 64의 단일 필터)
- pooling과 같은 차원 줄이기 방법은 사용하지 않음
- residual learning을 위해 skip connection
- center-surround : 중앙의 pixel을 추론하기 위해 주변의 pixel을 사용 
  - 장점 : 불량조건 문제에 주변 이미지가 제약을 주기 때문에 유용
  - 문제점 : 요구되는 주변 영역이 클 경우에 유용하지 않다. crop 후에 이미지가 너무 작아질 수 있다.
  - 해결 : feature map 사이즈를 모두 같게 하기 위해 convolution 전에 pad zero를 함 -> 좋은 결과
- network를 거쳐 이미지 detail이 예측되면 ILR 이미지를 추가하여 최종 HR 이미지를 생성
### 3.2 Training 
- x를 ILR(interpolated low-resolution), y를 HR로 둔다.
- y^ = f(x) 관계를 유추하는 모델 f를 학습(y^은 목표 HR이미지 평가)
- Loss : MSE 방법
#### 3.2.1 Residual learning
![residual image](https://user-images.githubusercontent.com/30404630/51880396-74ae9b00-23ba-11e9-85da-80f110ce4848.png)
- SRCNN : 많은 weight layer를 가짐으로써 long-term memory가 필요한 end-to-end 관계가 됨-> vanishing / exploding gradients 문제
- residual image r의 관계식 : r = y - x(대체로 r은 0이거나 작은 값)
- loss function : 1/2 ‖𝐫−𝑓(𝐱)‖^2
- residual image는 VDSR network의 loss layer에 반영됨
- loss layer 입력 값 : residual estimates, network input(ILR image), ground truth HR image
- final SR result = f(x) + x
- [훈련은 역전파에 기반한 mini-batch gradient decent를 사용하여 regression objective를 최적화함으로써 수행](https://arclab.tistory.com/150)
- SGD momentum : 0.9로 설정
- 훈련은 weight decay에 의해 정규화(L2 penalty : * 0.0001)
#### 3.2.2 High learning rates for very deep networks
- 낮은 learning rate : 수렴 속도가 늦음 
- 높은 learning rate : 수렴 속도 빠름 but vanishing / exploding gradients 문제
- 높은 learning rate(0.1)로 발생하는 문제를 adjustable gradient clipping을 통해 해결
#### 3.2.3 Adjustable gradient clipping
![gradient clipping](https://user-images.githubusercontent.com/30404630/51880397-74ae9b00-23ba-11e9-8fc5-2fde56f4c3b7.png)
- [gradient clipping](https://dhhwang89.tistory.com/90) : gradient 수치를 일정 범위로 제한.[−𝜃,𝜃]
  - 문제 : 활성화 함수의 미분 값이 매우 클 경우 outfitting이 일어나 cost function 값이 매우 커질 수 있음 -> learning rate 줄임 -> 학습 속도 감소, local minima에 갇힐 가능성
  - 부연설명 : gradient descent 함수가 back-propagation을 거쳐 함수의 미분 값이 여러번 곱해지게 되는데 1보다 작은 값이 곱해지면 vanishing(LSTM, GRU로 해결), 1보다 큰 값이 곱해지면 exploding gradient 문제가 발생(gradient clipping으로 해결)
- adjustable gradient clipping : 학습 속도를 담금질할때 마다 gradient clipping을 조정
  - [−𝜃/𝛾,𝜃/𝛾] (𝛾 is current learning rate) -> learning rate 수치가 변경될때 마다 clipping 범위가 바뀜.
#### 3.2.4 Multi-scale
![multo-scale](https://user-images.githubusercontent.com/30404630/51880398-75473180-23ba-11e9-9485-d56f784fd104.png)
- 각각의 scale factor 훈련 데이터 셋을 하나의 데이터 셋으로 통합
- parameter들이 정의된 모든 scale factor를 거쳐 공유됨 -> 네트워크 저장 / 복원의 경제적 방법
- input patch size = receptive field size
- mini-batch : 64 sub-image
- MatConvNet package 사용
- single-scale과 multi-scale의 비교는 4.3에!
## 4. Understanding Properties
(윤영빈)
### 1.The Deeper, the Better
- 모든 레이어에 대해 3*3 필터 사이즈 적용
- 첫번째 레이어에서는 3*3의 receptive field size 적용, 이후의 레이어들에에는 (w+2)*(h+2)의 receptive field size 적용 -> 깊이와 receptive field size는 비례하도록 함
- 인접한 픽셀이 더 많을수록 얻을 수 있는 정보가 늘어나므로, 더 큰 receptive field size에서 더 유용한 정보를 얻을 수 있음을 의미.
![fig3](https://postfiles.pstatic.net/MjAxOTAxMzBfMTE3/MDAxNTQ4ODM4MjE3ODQ1.lXV7i7csGdxCyPfWBuRNSudsUhbXBCw6l7v3TTXjftcg.sCrdHlr8t6bIp4N2DGO3EB-XBKWPI24qZCGr9h3gsVkg.PNG.nogadahalf12/1.png?type=w773)
- 추가로, 망이 깊을수록 SR performance가 높아짐을 실험적으로 증명했다 

### 2. Residual-Learning
![fig4](https://postfiles.pstatic.net/MjAxOTAxMzBfMjkz/MDAxNTQ4ODM4Mzk3NTc0.ngKbQSeWeT0AtV-Mx38hRIcB6GM6HZUafUhP94YMA1og.8Da7RZpExxOEU43CpWDJcHAxr9mvIIXj-DZNdks6Vkog.PNG.nogadahalf12/1.png?type=w773)
- Residual을 학습하는 것은 이전에도 몇 번 사용되었지만, Deep-Learning 기반의 학습에서 사용되지는 않았다
- 같은 조건의 망 두개를 두고, Residual을 학습하는 모델과 그렇지 않은 모델을 비교했을 때, Residual을 학습하는 쪽이 훨씬 더 빠르게 수렴하는 것을 알 수 있었다
- 또한, 위 그래프에서 알 수 있듯 더 높은 Performance를 보여준다
- 마지막으로, Learning Rate가 작을수록 수렴값에 도달하기 위한 시간이 오래 걸리고, 수렴값 또한 작았다

### 3. Single Model for Multiple Scales
![fig5](https://postfiles.pstatic.net/MjAxOTAxMzBfMTE2/MDAxNTQ4ODM4OTY3Njkx.TUmH8PcuzIOO4MX97muLqT1uPwKV6Tza6P1KqIdjVswg.-7dQMfavC4yQntDpWdGmxuV-Js6DEbEAnPwtIqYwYqEg.PNG.nogadahalf12/1.png?type=w773)
![else](https://postfiles.pstatic.net/MjAxOTAxMzBfMTE2/MDAxNTQ4ODM5Njg5ODYw.pjZZ05t0IduqNyJ5RHs2ZQNCjb2x72XQkb7ygMLG5Mwg.WMHX94hkbtjhuMLrKc6K3o2A5Ug0D2G99hkd2JMlf_0g.PNG.nogadahalf12/1.png?type=w773)
- 단일 scale factor를 학습한 모델은 다른 scale factor에 대해 좋은 성능을 보여주지 못했다
- 복수의 scale factor를 학습한 모델의 경우, 단일 scale factor를 학습한 모델과 비교해 비슷하거나 높은 수준의 성능을 보여주었다
- 또한, 더 큰 scale factor에 대해 단일 scale factor를 학습한 모델보다 더 좋은 성능을 보여주는 경향을 보였다
## 5. Experimental Result

**Training dataset**

BSD(Berkeley Segmentation Dataset) 291를 training dataset으로 사용하였다.

Data augmentation - roation, flip을 사용하였다.



**Test dataset**

4개의 test dataset을 사용하였다 .

1. Set 5

2. Set 14

3. Urban100 - challenging한 image들이 많이 들어 있다.

4. B100



**Training parameters**

depth 20

batch size 64

momentum 0.9

weight decay 0.0001

weight initialization: kaiming normalization

(https://pytorch.org/docs/stable/_modules/torch/nn/init.html)



* 80 epochs 만큼 Titan Z에서 4시간 동안 학습시켰다.(9960 iteration)

* 초기 Learning rate는 0.1으로 설정되었고 20 epoch마다 0.1을 곱하였다.



**BenchMark**

Bench marking을 위해서, "Anchored neighborhood

regression for fast example-based super-resolution"논문에서 소개한 framework를 사용하여 다른 methods와 비교하였다. 이 프레임 워크에서는 image를 bicubic interpolation을 적용 시켜주는 등의 작업을 해준다. 또한 image 가장자리의 픽셀들을 cropping 해준다.

![](https://3.bp.blogspot.com/-IN_ILztRnxU/XFFix9zgDdI/AAAAAAAAAT4/aJa7YaiODSoAO-UVZKa3x_JyJMowcHbxQCK4BGAYYCw/s1600/Screenshot%2Bfrom%2B2019-01-30%2B17-39-27.png)





 VDSR은 다른 모든 methods와 비교했을 때, PSNR 과 SSIM에 있어서 가장 높은 성능을 보였으며 inference time또한 제일 빨랐다.

![](https://2.bp.blogspot.com/-zXUPUgJUtdA/XFFjVilwpiI/AAAAAAAAAUE/FKUPP9MmxvgKs7_Ft58QzPqOsSzZzi7DwCK4BGAYYCw/s1600/Screenshot%2Bfrom%2B2019-01-30%2B17-41-47.png)

 





 그림 6에서 보면, VDSR만이 중간의 선들을 명확히 복원 하였고 그림 7에서는 다른 method보다 윤곽이 깔끔하고 선명한 것을 볼 수 있다.

## 6. Conclusion
(신은섭)

## ETC. 각자의 생각
- (김한주) : LR와 HR의 차이를 학습한다는 것이 간단해 보이지만 그 당시에는 기존 고정관념을 깨고 새로운 혁신적인 방법을 찾은 것이다. 대단하네요~
- (윤준현) : ESPCN에 비해 수식과 관련된 것이 간단해서 이해하기 쉬웠다. residual image를 활용해 보간된 저해상도 이미지를 고해상도로 dimension 변화 없이 SR한 것이 새로웠다.
- (배준기) : 캬 국뽕에 취한다
- (정준현)
- (윤영빈)
- (신은섭)