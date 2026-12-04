use std::io::stdout;
mod karakter;
use karakter::kyarakutaa;

use crossterm::{
	event::{read, Event, KeyCode},
	terminal::{disable_raw_mode, enable_raw_mode, Clear, ClearType},
	cursor::MoveTo,
	ExecutableCommand,
};

use ratatui::{
	backend::CrosstermBackend, 
	widgets::{Clear as ClearWidget, Block, Borders, Paragraph, List, ListItem}, 
	Terminal,
};

use ratatui::style::{
	Color,
	Style
};

use ratatui::layout::{
	Layout, 
	Constraint, 
	Direction
};

enum Satir {
    Karakter(usize),
    Fork,
    YeniEkle,
}

struct App {
    sekme: usize,
    karakterler: Vec<kyarakutaa>,
    yazma_modu: bool,
    tampon: String,
    durum: String,
}

fn main() -> std::io::Result<()>{

	let mut out = stdout();
	out.execute(Clear(ClearType::All))?.execute(MoveTo(0, 0))?;
	enable_raw_mode()?;

	let mut app = App{
		sekme: 0,
		karakterler: karakter::yukle(),
		yazma_modu: false,
		tampon: String::new(),
		durum: String::from(" [F1] quit | [Enter] sec"),
	};

	let mut terminal = Terminal::new(CrosstermBackend::new(stdout()))?;

	loop{

    	let mut gorunen = Vec::new();
			for (i, k) in app.karakterler.iter().enumerate() {
    		let durum = if k.acik { "[-]" } else { "[+]" };
    		gorunen.push((format!("{} {}", durum, k.isim), Satir::Karakter(i)));
    			if k.acik {
        			for (j, fork) in k.forklar.iter().enumerate() {
        			let dal = if j + 1 == k.forklar.len() { " └─" } else { " ├─" };
            		gorunen.push((format!("{} {}", dal, fork), Satir::Fork));
        			}
    			}
			}

			let ekle_etiket = if app.yazma_modu {
				format!("[*] Isim girin: {}_", app.tampon)
			} else {
				String::from("[*] Yeni Karakter Olustur")
			};
			gorunen.push((ekle_etiket, Satir::YeniEkle));

		terminal.draw(|frame|{
			let ana_parcalar = Layout::default()
			.direction(Direction::Vertical)
			.constraints([Constraint::Min(1), Constraint::Length(1),])
			.split(frame.size());

			let cerceve = Block::default().borders(Borders::ALL);

			let ogeler: Vec<ListItem> = gorunen.iter().enumerate().map(|(i, (isim, _))| {
				if i == app.sekme {
					ListItem::new(format!("> {}", isim)).style(Style::default().fg(Color::Black).bg(Color::White))
				} else {
					ListItem::new(format!("  {}", isim))
				}
			}).collect();	

			let liste = List::new(ogeler).block(cerceve);
			frame.render_widget(ClearWidget, frame.size());
			frame.render_widget(liste, ana_parcalar[0]);

			let alt_bilgi = Paragraph::new(app.durum.as_str());
			frame.render_widget(alt_bilgi, ana_parcalar[1]);
		})?;

		if let Event::Key(key_binds) = read()?{

			if app.yazma_modu {
    		match key_binds.code {
        		KeyCode::Esc => {
            		app.yazma_modu = false;
            		app.tampon.clear();
        		}

        		KeyCode::Backspace => {
            		app.tampon.pop();
        		}

        		KeyCode::Char(c) if c != '|' && c != ',' => {
            		app.tampon.push(c);
        		}

        		KeyCode::Enter => {
            		let isim = app.tampon.trim().to_string();
            		if !isim.is_empty() {
                		app.karakterler.push(kyarakutaa {
                    		isim,
                    		forklar: vec![String::from("ana_dal")],
                    		acik: false,
                		});

                		if let Err(e) = karakter::kaydet(&app.karakterler) {
                    		app.durum = format!(" DISK HATASI: {}", e);
                		}
            		}
            		app.tampon.clear();
            		app.yazma_modu = false;
        		}
       			 _ => {}
    		}
			}
			else {
			let toplam = gorunen.len();
			match key_binds.code {
				KeyCode::F(1) => break,
        		KeyCode::Down | KeyCode::Tab => app.sekme = (app.sekme + 1) % toplam,
        		KeyCode::Up => app.sekme = (app.sekme + toplam - 1) % toplam,
        		KeyCode::Enter => match gorunen.get(app.sekme) {
        			Some((_, Satir::Karakter(idx))) => app.karakterler[*idx].acik = !app.karakterler[*idx].acik,
            		Some((_, Satir::YeniEkle)) => app.yazma_modu = true,
            		_ => {}
            	},
            	_ => {}
            }
        	}
		}
	}
	disable_raw_mode()?;
	let mut out = stdout();
	out.execute(Clear(ClearType::All))?.execute(MoveTo(0, 0))?;
	Ok(())
}