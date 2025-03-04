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


  
