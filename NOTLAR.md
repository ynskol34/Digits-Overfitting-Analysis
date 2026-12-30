# Proje Geliştirme Notları

Bu dosya, Digits Overfitting Analysis projesinin geliştirilmesi sırasında yapılan çalışmaları, karşılaşılan sorunları ve elde edilen deneyimleri açıklamaktadır.

## 1. Geliştirme Süreci

- Projede kullanılmak üzere Scikit-learn kütüphanesinde bulunan Digits veri seti seçildi.
- Veri setinin örnek sayısı, özellik sayısı ve sınıf bilgileri incelendi.
- Veriler, sınıf dağılımı korunacak şekilde %80 eğitim ve %20 test olarak ikiye ayrıldı.
- Decision Tree algoritmasında `max_depth` parametresi 1 ile 20 arasında değiştirilerek deneyler gerçekleştirildi.
- Random Forest algoritmasında farklı `n_estimators` değerleri kullanılarak ek deneyler yapıldı.
- Modellerin eğitim ve test doğrulukları hesaplandı ve sonuçlar CSV dosyalarına kaydedildi.
- Deney sonuçlarını daha kolay yorumlayabilmek için grafikler oluşturuldu.
- Precision, Recall ve F1-score metrikleri kullanılarak ek model değerlendirmesi yapıldı.
- Son olarak Decision Tree ve Random Forest modellerinin performansları karşılaştırıldı.

## 2. Karşılaşılan Sorunlar ve Çözümler

- Projenin başlangıcında gerekli Python kütüphanelerinin kurulması gerekiyordu. `requirements.txt` dosyası oluşturularak gerekli bağımlılıklar toplu şekilde kuruldu.
- Model deneylerinin sonuçlarının yalnızca terminalde görüntülenmesi yeterli bulunmadı. Sonuçların daha sonra incelenebilmesi için CSV dosyalarına kaydedilmesi sağlandı.
- Random Forest deneyleri sırasında paralel işlem kullanımında Matplotlib/Tkinter kaynaklı bazı uyarılar görüldü. `n_jobs` parametresi 1 olarak değiştirilerek deneyler yeniden çalıştırıldı ve uyarı tekrar görülmedi.
- Model sonuçlarının daha anlaşılır olması için Decision Tree ve Random Forest grafiklerinin ayrı ayrı oluşturulması sağlandı.
- Farklı değerlendirme ölçütlerine ihtiyaç duyulduğu için Accuracy değerlerine ek olarak Precision, Recall ve F1-score hesaplamaları eklendi.

## 3. Deneylerden Öğrenilenler

- Decision Tree modelinde düşük `max_depth` değerlerinin yetersiz öğrenmeye neden olabileceği gözlemlendi.
- Ağaç derinliği arttıkça eğitim doğruluğunun yükseldiği, ancak test doğruluğunun aynı oranda yükselmediği görüldü.
- Eğitim doğruluğunun %100'e ulaşması, modelin yeni verilerde de aynı başarıyı göstereceği anlamına gelmemektedir.
- Bu durum, aşırı öğrenme (Overfitting) kavramını deneysel olarak anlamaya yardımcı oldu.
- Random Forest modelinin bu veri seti ve deney koşullarında Decision Tree modelinden daha yüksek test doğruluğu elde ettiği görüldü.

## 4. Genel Değerlendirme

Bu proje sayesinde makine öğrenmesinde eksik öğrenme (Underfitting) ve aşırı öğrenme (Overfitting) kavramları uygulamalı olarak incelendi. Model parametrelerinin değiştirilmesinin eğitim ve test performanslarını nasıl etkilediği gözlemlendi. Ayrıca farklı performans metriklerinin kullanılması ve deney sonuçlarının grafiklerle görselleştirilmesi konusunda deneyim kazanıldı.

**Not:** Elde edilen sonuçlar kullanılan Digits veri seti, eğitim-test ayrımı ve deneylerde seçilen parametrelerle sınırlıdır. Farklı veri setlerinde ve farklı deney koşullarında sonuçlar değişebilir.