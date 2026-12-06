import argparse
from concurrent.futures import ThreadPoolExecutor
from smoketrail.settings import config, save, REPORTS
from smoketrail.data import air, fires, weather

def download(source, cfg):
    if source == 'fires':
        save(fires.download(cfg), 'fires')
    elif source == 'weather':
        save(weather.download(cfg), 'weather')
    else:
        sensors, aq, coverage = air.download(cfg)
        coverage.to_csv(REPORTS / 'coverage.csv')
        save(sensors, 'sensors')
        save(sensors.drop(columns='sensor_id').drop_duplicates('station_id'), 'stations')
        save(aq, 'pm25')
        if sensors.empty:
            print('No OpenAQ station met the training coverage requirement. Consider the CPCB fallback.')
        if not cfg.get('cpcb_fallback') and (coverage[cfg['seasons']] < cfg['min_training_coverage']).mean().max() >= .5:
            print('OpenAQ has low coverage at many stations in at least one season. Consider the CPCB fallback.')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', choices=['all', 'fires', 'air', 'weather'], nargs='?', default='all')
    target = parser.parse_args().source
    cfg = config()
    if target == 'all':
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda source: download(source, cfg), ('fires', 'air', 'weather')))
    else:
        download(target, cfg)

if __name__ == '__main__':
    main()
