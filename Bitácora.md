# 31 de marzo de 2025

  * He estado experimentando bastante:
    * Ahora en vez del MelSpectograma uso simplemente la STFT. Obteniendo la mangitud y la fase del audio se puede reconstruir a la perfección, pero esto teniendo problemas con el entrenamiento. Primero, no es fácil hacer que el decoder traiga de vuelta la dimensión esperada. Segundo, el entrenamiento lleva más tiempo que antes (alrededor de 5 mins por epoch, 50 epochs en total).


# 20 de marzo de 2025

  * Mirar normalizaciones de datos. Tal vez no hagan falta normalizaciones (ver la cota de losd atos de entrada y así puedo interpretar la pérdida que me sale de 4 por ejemplo).

  * hop_length - Phasing

  * Pooling?

# 19 de marzo de 2025

A hablar en la reunión del 20 de marzo:

  * Incertidumbre de cuáles son los mejores parámetros (ya lo comenté en algún email). He estado probando bastantes configuraciones, con el mínimo error obtenido siendo alrededor de 4 (usando `MSELoss`).
  * La elección de función de pérdida me pierde un poco. Principalmente he usado MSELoss pero esta no está normalizada. He probado tb `NormalizedRootMeanSquaredError` con `normalization = 'mean', 'std', 'l2`'. 'mean' me da `loss = -inf`. `l2` provee valores muy bajos de pérdida.

<img width="427" alt="Screenshot 2025-03-19 at 09 36 45" src="https://github.com/user-attachments/assets/b20eab8e-07da-46d0-92db-bb604d2e3ffe" />

  * Creo que el principal bottleneck de la arquitectura en términos de precisión es la transformación de waveform a mel-spectograma. Simplemente transformando una señal en su mel-spectograma y trayéndola de vuelta se pierde en general bastante calidad.

  * Parte de la información que aprendo viene de blogs (Medium) o páginas web, y no artículos científicos. ¿Importa mucho? ¿Se citan las webs y ya está?

  * He intentado probar pooling en vez de solo `stride=2` pero no he conseguido que vayan bien los tamaños (hay una diferencia en la anchura 248 vs 251 que probablemente se deba al output_padding).

# 18 de marzo de 2025

* Estoy intentando introducir normalización para mejorar los resultados. Ayer, 17 de marzo, conseguí que la pérdida bajase de 2000 a poco más de 100, pero sigue sin ser suficiente (los resultados siguen siendo bastante malos), aunque es verdad que solo estoy entrenando con 1000 ejemplos.

* He mejorado considerablemente la minimización de la pérdida. Debería normalizarla para ver de qué pérdida estamos hablando realmente.

* Ahora loggeo los resultados de entrenamiento con sus configuraciones para poder compararlas cómodamente.

* Creo que el principal problema está en encontrar los parámetros óptimos del MelSpectogram

# 17 de marzo de 2025

* Me he peleado con el `Decoder` para que traiga de vuelta las dimensiones correctas. Para ello he tenido que ajustar el `output_padding` dinámicamente en cada capa convolucional traspuesta del `Decoder`. Ahora parece que ya no hay size mismatches.

# 14 de marzo de 2025

* Entrenamiento por fin factible con la máquina prestada por la UCM
* Tras varias configuraciones de los parámetros de entrenamiento (función de pérdida, learning rate, número de epochs, filters, dimensión latente, tamaño del subconjunto de training y características del MelSpectogram), no he conseguido una reconstrucción decente de los audios a través del Autoencoder.
* Buscando una función de pérdida factible para el entrenamiento, me he encontrado con este recurso, que tiene bastantes similitudes con el modelo que yo quiero construir (mismo dataset, uso de encoder/decoder), aunque también presenta algunas diferencias como el hecho de que ellos usan un LSTM previo al decoder. La fuente es [esta](https://scontent-mad1-1.xx.fbcdn.net/v/t39.8562-6/240834622_997590737739307_5513666903256671510_n.pdf?_nc_cat=101&ccb=1-7&_nc_sid=e280be&_nc_ohc=gE-m4v02trgQ7kNvgEEnfJv&_nc_oc=AdjfY0ccEm2NQKlQIbZgIUiaL7DZCuntD_wnIu1dZraXRPQ_wqDDNXzBp26G8U6d-aY&_nc_zt=14&_nc_ht=scontent-mad1-1.xx&_nc_gid=AcllDCfszFKErumdn8MAZ_D&oh=00_AYH3AXBxRfe4wxmZSLTCVkU8su_YKue6xuCfcuGKLiLmPw&oe=67DA19FB).
* Otra fuente útil para hablar de la generación de música en el dominio de la forma de onda (waveform) es [este blog](https://sander.ai/2020/03/24/audio-generation.html).


# 12 de marzo de 2025

* Tras varios intentos, no he podido subir de ninguna manera el archivo `training.zip` a `Gradient`, dado que se produce un error desconocido. Seguramente se deba al gran tamaño del archivo (23 GB), y me planteo truncar el dataset, aunque esto no es trivial.

* Para comenzar a escribir la sección 2 (State of the Art) de la memoria, he leído [A Brief History of Algorithmic Composition
](https://ccrma.stanford.edu/~blackrse/algorithm.html).
  * Griegos, Mozart
  * Diferentes paradigmas de composición musical (Rule-Based, Stochastic and AI-driven)


# 11 de marzo de 2025

* Migración a la plataforma [Paperspace (Gradient)](https://www.paperspace.com/artificial-intelligence) para poder entrenar con tiempos factibles

* Implementación del VAE en `models.py`

* `TODO`: subir training.zip a `Gradient` y testear el tiempo de training

# 10 de marzo de 2025

Implementación de la clase `Autoencoder`, que servirá de base tanto para los posteriores `VAE` y `CVAE`.

* He hecho un test para ver que aplicar el encoder a un sample del dataset, y acto seguido aplicar el decoder a este, debería devolver las dimensiones de entrada. Al principio, debido a la anchura no múltiplo de 2 del Mel-Espectograma (126) (tamaño del espectograma: `[num_channels, height, width] = [1, 64, 126]`), las tres capas convolucionales del encoder devolvían un output para la anchura de 15. La fórmula del output de una capa convolucional es:

$$
O = 1 + \big\lfloor{\frac{I + 2P - K}{S}}\big\rfloor
$$

donde:

  * $I$ es el tamaño de entrada (en nuestro caso $126$)
  * $P$ es el padding aplicado en la convolución
  * $K$ es el tamaño del kernel (tamaño $K \times K$)
  * $S$ es el stride del kernel

Aplicando esta fórmula con mis parámetros (distintos para la capa de convolución y para la de _pooling_), se llegaba a una anchura de 15, y surgían problemas al intentar reestablecerla a 128 en el decoder.

Sin embargo, estableciendo una anchura de 128 en vez de 126 (cambiando `hop_length` de 512 a un valor en el intervalo $[501, 503]$), ya se obtiene de vuelta el tamaño de entrada del tensor.

Además, una nota importante en la definición del encoder y decoder, es que tenemos dos opciones en cuanto a la reducción de dimensionalidad en el encoder:

1. Usar un kernel 3x3 con stride = 1 = padding y posteriormente avgPooling o maxPooling con un kernel 2x2, stride = 2 y padding = 0 para realizar la reducción de dimensión. En este caso, el decoder necesita reconstruir con bloques deconvolucionales que usen los parámetros del pooling, es decir: kernel 2x2, stride = 2 y padding = 0.
 
2. Usar un kernel 3x3 con stride = 2, padding = 1 y sin pooling, de manera que el decoder use directamente estos parámetros para la reconstrucción. 

[Este recurso](https://medium.com/@girishajmera/beyond-max-pooling-adopting-strided-convolutions-for-enhanced-anomaly-detection-064ae7985aac#:~:text=Max%20Pooling%20only%20propagates%20the,information%20about%20the%20surrounding%20pixels.) habla de cómo algún experimento ha observado que la primera opción ha dado mejores resultados que la segunda. Por ello, escojo la primera a priori.

# 4 de marzo de 2025

* Lectura de _[Introduction to Variational Autoencoders (VAEs) in AI Music Generation](https://yuehan-z.medium.com/introduction-to-vaes-in-ai-music-generation-d8e0cfc2245b)_

* Lectura de _[Convolutional Neural Networks: A Comprehensive Guide](https://medium.com/thedeephub/convolutional-neural-networks-a-comprehensive-guide-5cc0b5eae175#6caf)_

* [Recurso](https://poloclub.github.io/cnn-explainer/) para entender cómo funciona internamente la convolución


# 3 de marzo de 2025

* Lectura de _[The History of Artificial Intelligence in Music](https://www.researchgate.net/profile/Selin-Oezdemir-18/publication/388174824_IV_International_Music_and_Fine_Arts_Education_Symposium_BookMUZIK_ve_GUZEL_SANATLAR_EGITIMI/links/678cf6621ec9f9589f4f99a8/IV-International-Music-and-Fine-Arts-Education-Symposium-Book-MUeZIK-ve-GUeZEL-SANATLAR-EGITIMI.pdf#page=35)_:

  * Puede servir para la sección "Estado de la cuestión"

* Lectura de la introducción de _[Handbook of Artificial Intelligence for Music](https://link.springer.com/chapter/10.1007/978-3-030-72116-9_7)_:

  * La introducción puede servir para la historia de la música y la IA
  * Menciona: The papers appearing in the Computer Music Journal (started in 1977) and the historical collection of Stephan Schwanauer and David Levitt (1993) are important resources to track these developments. 

* Lectura de _[From artificial neural networks to deep learning for music generation: history, concepts and trends
](https://link.springer.com/article/10.1007/s00521-020-05399-0)_

  * Habla de cómo se podría considerar por ejemplo a Mozart como uno de los precursores de la composición musical algorítmica
  * Tiene un análisis bastante bueno de las estrategias y tecnologías usadas de IA en música!


# 26 de febrero de 2025

* Limpiado del dataset (training, validation y testing), que ha consistido en transformar los .gz en .zip y en asegurarme de que todos los samples contenían las mismas características (duración, número de canales, sample rate, ...).
* Correcciones en la implementación de la clase `Nsynth`:
  * Ahora los datasets se abren como zips (ocupan mucho menos que como carpetas)
  * Para la metadata recogida de un dataset, se transforman algunas de las _features_ de tipo `string` a enteros de forma que la clase `DataLoader` no tenga problemas en realizar _stacking_ entre samples para formar los _batches_. Esto es realizado con la función `process_data` alojada en `utils.py`.
  * Uso de `MelSpectogram` como transformación de los archivos `.wav`.
* Usando `torchaudio.info()`, podemos ver que nuestros samples son de la siguiente manera:
  * `AudioMetaData(sample_rate=16000, num_frames=64000, num_channels=1, bits_per_sample=16, encoding=PCM_S)`
* Primera visualización de la forma de onda (_waveform_) de un archivo de audio `.wav` y su Mel-Espectograma (la visualización se puede reproducir en el notebook `00_audio_visuals.ipynb`):

![original_waveform](https://github.com/user-attachments/assets/279a9f3b-8217-4d31-9242-365630287086)
![mel-spectogram](https://github.com/user-attachments/assets/b0252358-fd72-4542-b937-ff3d90416340)

* Medidos tiempos de carga y procesamiento por parte de la clase `NSynth` de los dataset de testing, validation y training:
  * Testing (~500MB): `__init__ took 0.1022 seconds to complete.`
  * Validation (~1GB): `__init__ took 0.2339 seconds to complete.`
  * Training (~23GB): `__init__ took 5.6390 seconds to complete.`


# 25 de febrero de 2025

* Implementación de la clase del dataset (`Nsynth`), heredando de la clase `Dataset` de `Pytorch`

# 24 de febrero de 2025

* Lectura de _[Implementing Variational Autoencoders from scratch](https://medium.com/@sofeikov/implementing-variational-autoencoders-from-scratch-533782d8eb95)_:
  * Escrito en torch
  * Puede server como punto de partida para el código

* Lectura de _[Variational AutoEncoders (VAE) with PyTorch](https://avandekleut.github.io/vae/)_

  * The [manifold hypothesis](https://deepai.org/machine-learning-glossary-and-terms/manifold-hypothesis) states that real-world high-dimensional data actually consists of low-dimensional data that is embedded in the high-dimensional space. This means that, while the actual data itself might have hundreds of dimensions, the underlying structure of the data can be sufficiently described using only a few dimensions.

* Lectura de las bases de [Pytorch](https://pytorch.org/tutorials/beginner/basics/intro.html)

* Investigación sobre cómo importar los datasets de NSynth sin descargarlos localmente (ocupan mucho espacio)

* Posible uso de AWS SageMaker para entrenamiento rápido


# 22 de febrero de 2025

* Creación del resumen de actividad del TFG

* Lectura de _[Introduction to Autoencoders](https://arxiv.org/abs/2201.03898)_:
  * Recurso útil para explicar lo que son y motivar sus usos genéricos
  * Puedo hablar sobre el dataset MINST como ejemplo de los usos de un AE
  * Menciona que los Convolutional AEs son en general más eficientes (especialmente para el procesamiento de imágenes) que los Feed-Forward AEs (tal vez se pueda realizar una comparación de resultados con las dos arquitecturas distintas).

* Lectura parcial de [Autoencoders](https://arxiv.org/abs/2003.05991):
  * Sección 3 (Variational Autoencoders):
      * Introducidos por primera vez en [Auto-Encoding Variational Bayes]((https://arxiv.org/abs/1312.6114)) .
      * Introducción de la **Kullback-Leibler divergence** en la función de pérdida para tratar de minimizar la diferencia entre las distribuciones real y la estimada en el VAE.
      * Introducción del **Reparameterization Trick** (usado en el artículo original).
  * El artículo habla también de los usos de los AEs en los sistemas de recomendación (interesante).
  * Comparación entre VAEs y GANs. Los GANs son otro modelo generativo.

* Lectura del artículo _[Mathematics Behind Variational Autoencoders](https://medium.com/@j.zh/mathematics-behind-variational-autoencoders-c69297301957)_:
  * Puede servir para introducir los fundamentos teóricos de los VAEs. Los VAEs pueden ser vistos como versiones probabilísticas de los AE, y aunque comparten cierta arquitectura, VAEs y AEs también tienen diferencias notables.
  * Takeaways del artículo:
    1. VAE are proposed to address three statistical problems, which are respectively the parameter estimation, the posterior inference, and the marginal distribution inference.
    2. By using variational methods, we can construct a parameter optimization problem whose loss function is Negative ELBO, which can be solved by the reparameterization trick and stochastic gradient descent algorithm.
    3. The recognition model q(z|x; ϕ) introduced by the variational method, and the pre-defined generative model p(x|z; θ) correspond to the probabilistic encoder and decoder, while the loss function can be interpreted as the combination of the reconstruction loss as well as a regularizer.

* Lectura de _[The Mathematics of VAEs](https://davidstutz.de/the-mathematics-of-variational-auto-encoders/)_:
  * Presenta una definición más general de los espacios latentes que se podría mencionar.
  * Desarrollo bastante detallado de las matemáticas en las que se apoyan los VAEs

* Lectura de _[An Introduction to Convolutional Neural Networks](https://arxiv.org/abs/1511.08458)_ 


  
