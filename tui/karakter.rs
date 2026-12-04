use std::fs;
use std::io;

const DOSYA_YOLU: &str = "kyarakutaa.txt";
const GECICI_YOL: &str = "kyarakutaa.txt.tmp";

pub struct kyarakutaa {
    pub isim: String,
    pub forklar: Vec<String>,
    pub acik: bool,
}

pub fn yukle() -> Vec<kyarakutaa> {
    let Ok(icerik) = fs::read_to_string(DOSYA_YOLU) else {
        return vec![kyarakutaa {
            isim: String::from("varsayilan"),
            forklar: vec![String::from("ana_dal")],
            acik: false,
        }];
    };

    icerik
        .lines()
        .filter_map(|satir| {
            let (isim, fork_str) = satir.split_once('|')?;
            if isim.trim().is_empty() {
                return None;
            }
            let forklar = if fork_str.is_empty() {
                Vec::new()
            } else {
                fork_str.split(',').map(String::from).collect()
            };
            Some(kyarakutaa {
                isim: isim.to_string(),
                forklar,
                acik: false,
            })
        })
        .collect()
}

pub fn kaydet(liste: &[kyarakutaa]) -> io::Result<()> {
    let mut cikti = String::new();
    for k in liste {
        cikti.push_str(&format!("{}|{}\n", k.isim, k.forklar.join(",")));
    }
    fs::write(GECICI_YOL, cikti)?;
    fs::rename(GECICI_YOL, DOSYA_YOLU)
}