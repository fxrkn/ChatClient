# ChatClient mimarisi

27 Aralık 2026, `memory-notes` dalı.

```mermaid
flowchart TD
    U(["Mesajın"]) --> F{"Notlar prompt'un<br/>dörtte birine sığıyor mu?"}
    DB[("Notlar<br/>SQLite ve notes.jsonl")] --> F
    F -->|"evet: hepsi"| P["Prompt:<br/>kart, notlar, geçmiş, mesajın"]
    F -->|"hayır: sabitler ve en yeniler"| P
    F -->|"sığmayan eskiler"| S{"Seçici (selector)<br/>küçük model"}
    S -->|"gerekli 0-3 not"| P
    P --> M["Sohbet modeli"]
    M --> R(["Cevap"])
    R --> Q{"Yeterince yazışıldı mı,<br/>sohbetten çıkıldı mı?"}
    Q -->|"evet, arka planda"| W["Çıkarıcı (extractor)<br/>iyi model"]
    W --> C{"Alıntı sohbette<br/>gerçekten var mı?"}
    C -->|"var"| DB
    C -->|"yok"| X["Atılır"]
    K(["/memory ile düzeltme"]) --> DB
```

- **Asıl kaynak dosyalardır:** kart, sohbetler, `notes.jsonl`. SQLite bunlardan kurulur.
- **Her sohbet kendi hikâyesidir.** Notlar sohbete aittir, yeni sohbet notsuz başlar. Eski hikâyeye `/chats` ile dönülür.
- **Önce sığdır, sığmazsa seç.** Seçici yalnızca notlar yerini aşınca çalışır, geç kalırsa seçtiği sonraki mesaja kalır.
- **Her not** dayandığı sözle gider, eskiden yeniye sıralı.
- **Hikâyenin zamanı gerçek saat değildir.** Karaktere tarih ya da ne kadar ara verildiği söylenmez, günü kullanıcı yazarak ilerletir. Karaktersiz sohbet tarihi bilir.
- **Karar modelin, denetim kodun:** kod sığdırır, alıntıyı doğrular, saklar.
- **Model seçilmezse o parça çalışmaz.**
- **Özel sohbet** iki modele de gitmez, not da almaz.
- **Pencere dolunca** bu sohbetin eski kısmı özet olarak prompt'a girer. Özeti `/utility` modeli yazar, seçilmediyse sohbet modeli.

Kod: `memory/selector.py`, `memory/extractor.py`, `memory/notes.py`, hepsini bağlayan `memory/engine.py`.
