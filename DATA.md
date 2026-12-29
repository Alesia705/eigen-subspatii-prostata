# Proveniența datelor



Sursa originală a imaginilor: Litjens, G., Debats, O., Barentsz, J., Karssemeijer, N., & Huisman, H. (2017). SPIE-AAPM PROSTATEx Challenge Data (Version 2), The Cancer Imaging Archive. https://doi.org/10.7937/K9TCIA.2017.MURS5CL (TCIA, CC BY 3.0). Adnotări: Cuocolo, R. et al. (2021), Quality control and whole-gland, zonal and lesion annotations for the PROSTATEx challenge public dataset, European Journal of Radiology, 109647. https://doi.org/10.1016/j.ejrad.2021.109647; https://github.com/rcuocolo/PROSTATEx_masks (CC BY 4.0).

Matricea `adc` conține 299 decupaje 64×64, convenție 0–255. `gleason` conține grupul de grad prelucrat 0–5, `pacient` identificatorul de grup, `id` identificatorul leziunii. Nu utilizăm T2 și `semnificativ`. Eticheta 1 se definește prin `gleason>0`; 0 înseamnă fără cancer raportat (benign prezumat, nu confirmat pentru toate leziunile). Nu tratăm aceste date drept diagnostic cert. În experiment, matricea ADC este convertită în float [0,1] fără redimensionare sau normalizare per imagine. Datele de test nu participă la antrenare și alegerea hiperparametrilor.

Implementarea `main.py` și `predict.py`, evaluarea, figurile și redactarea sunt noi, realizate pentru acest proiect; nu au fost copiate scripturile sau rezultatele sursei datelor.
