# 22 de febrero de 2025

* Creación del resumen de actividad del TFG

* Lectura de _Introduction to Autoencoders_ (https://arxiv.org/abs/2201.03898):
  * Recurso útil para explicar lo que son y motivar sus usos genéricos
  * Puedo hablar sobre el dataset MINST como ejemplo de los usos de un AE
  * Menciona que los Convolutional AEs son en general más eficientes (especialmente para el procesamiento de imágenes) que los Feed-Forward AEs (tal vez se pueda realizar una comparación de resultados con las dos arquitecturas distintas).

* Lectura parcial de _Autoencoders_ (https://arxiv.org/abs/2003.05991):
  * Sección 3 (Variational Autoencoders):
      * Introducidos por primera vez en Auto-Encoding Variational Bayes (https://arxiv.org/abs/1312.6114).
      * Introducción de la **Kullback-Leibler divergence** en la función de pérdida para tratar de minimizar la diferencia entre las distribuciones real y la estimada en el VAE.
      * Introducción del **Reparameterization Trick** (usado en el artículo original).
  * El artículo habla también de los usos de los AEs en los sistemas de recomendación (interesante).
  * Comparación entre VAEs y GANs. Los GANs son otro modelo generativo.

* Lectura del artículo _Mathematics Behing Variational Autoencoders_ (https://medium.com/@j.zh/mathematics-behind-variational-autoencoders-c69297301957):
  * Puede servir para introducir los fundamentos teóricos de los VAEs. Los VAEs pueden ser vistos como versiones probabilísticas de los AE, y aunque comparten cierta arquitectura, VAEs y AEs también tienen diferencias notables.
  * Takeaways del artículo:
    1. VAE are proposed to address three statistical problems, which are respectively the parameter estimation, the posterior inference, and the marginal distribution inference.
    2. By using variational methods, we can construct a parameter optimization problem whose loss function is Negative ELBO, which can be solved by the reparameterization trick and stochastic gradient descent algorithm.
    3. The recognition model q(z|x; ϕ) introduced by the variational method, and the pre-defined generative model p(x|z; θ) correspond to the probabilistic encoder and decoder, while the loss function can be interpreted as the combination of the reconstruction loss as well as a regularizer.

* Lectura de _The Mathematics of VAEs_ (https://davidstutz.de/the-mathematics-of-variational-auto-encoders/):
  * Presenta una definición más general de los espacios latentes que se podría mencionar.
  * Desarrollo bastante detallado de las matemáticas en las que se apoyan los VAEs

* Lectura de _An Introduction to Convolutional Neural Networks_ (https://arxiv.org/abs/1511.08458):
  * 


  
