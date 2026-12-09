"""Figure 1 matching the NCC primary cohort and exposure window.

May–August discharges in 2021–2024; commercial/managed Medicaid; complete
temperature follow-up on days 1–60 after discharge. Existing cohort eligibility
(including coverage through day 90) is retained. No outcome models are refitted.

Outputs: fig1_exposure_60day.png/.pdf/.svg, matching caption and aggregate source
data under outputs/ncc_figure1_60day. The older 90-day figure is left unchanged.
Install the packages in requirements.txt before running.
"""
from pathlib import Path
import hashlib
import io
import json
import os
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
OUT = ROOT / 'outputs'
DETAIL = OUT / 'ncc_figure1_60day'
DETAIL.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(DETAIL / 'mplconfig'))

# Load the runtime's scientific packages before adding the existing DuckDB path.
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from matplotlib.ticker import FuncFormatter

import duckdb
import shapefile
from pyproj import CRS, Transformer

XWALK = WORKSPACE / 'Crosswalks'
MIN_CELL = 11
BLUE = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
ORANGE = ['#fde4d8', '#f8bfa3', '#f39a70', '#eb6834', '#c94f1f', '#9c3a14', '#6e280c']
INK, MUTED, BORDER = '#0b0b0b', '#52514e', '#c9c8c3'


def aggregate_exposure():
    con = duckdb.connect()
    path = OUT / 'individual_ed60.parquet'
    # This is the same saved delivery-level input and filter as the warm payer
    # model, including prepare()'s complete-temperature-follow-up requirement.
    con.execute('''CREATE TEMP TABLE cohort AS
        SELECT zip3, discharge, pay_type, hot_days, n_days
        FROM read_parquet(?)
        WHERE year(discharge) BETWEEN 2021 AND 2024
          AND month(discharge) BETWEEN 5 AND 8
          AND pay_type IN ('COMMERCIAL', 'MANAGED MEDICAID')
          AND n_days = 60''', [str(path)])
    overall = con.execute('''SELECT count(*) AS deliveries,
        count(DISTINCT zip3) AS zip3,
        sum((hot_days > 0)::INTEGER) AS exposed_deliveries,
        avg((hot_days > 0)::INTEGER) AS share_exposed,
        avg(hot_days) AS mean_hot_days,
        min(hot_days) AS min_hot_days, max(hot_days) AS max_hot_days,
        count(*) FILTER (WHERE zip3 IS NULL OR hot_days IS NULL) AS missing
        FROM cohort''').df().iloc[0].to_dict()
    month = con.execute('''SELECT month(discharge) AS discharge_month,
        count(*) AS deliveries, sum((hot_days > 0)::INTEGER) AS exposed_deliveries,
        avg((hot_days > 0)::INTEGER) AS share_exposed,
        avg(hot_days) AS mean_hot_days
        FROM cohort GROUP BY 1 ORDER BY 1''').df()
    by_zip = con.execute('''SELECT zip3, count(*) AS deliveries,
        sum((hot_days > 0)::INTEGER) AS exposed_deliveries,
        avg((hot_days > 0)::INTEGER) AS share_exposed
        FROM cohort GROUP BY 1 ORDER BY 1''').df().set_index('zip3')
    payers = con.execute('SELECT pay_type, count(*) AS n FROM cohort GROUP BY 1').fetchall()
    con.close()
    saved = json.loads((OUT / 'ncc_sample.json').read_text())
    assert int(overall['deliveries']) == saved['deliveries']
    assert int(overall['zip3']) == saved['zip3']
    assert np.isclose(overall['share_exposed'], saved['share_deliveries_any_hot_day'], atol=1e-12)
    assert int(overall['missing']) == 0
    assert overall['min_hot_days'] >= 0 and overall['max_hot_days'] <= 60
    assert month.discharge_month.tolist() == [5, 6, 7, 8]
    overall['deliveries_by_payer'] = dict(payers)
    return overall, month, by_zip


def geographic_data():
    w = pd.read_csv(XWALK / 'tract_zip3_weights_032023.csv', dtype={'zip3': str, 'tract': str})
    c = pd.read_csv(XWALK / 'census2020_tract_centroids.csv', dtype={'geoid': str})
    m = w.merge(c, left_on='tract', right_on='geoid', validate='many_to_one')
    g = m.assign(wlat=m.lat*m.weight, wlon=m.lon*m.weight).groupby('zip3')[['wlat','wlon','weight']].sum()
    pts = pd.DataFrame({'lat':g.wlat/g.weight,'lon':g.wlon/g.weight})
    project = Transformer.from_crs('EPSG:4326', 'EPSG:5070', always_xy=True)
    pts['x'], pts['y'] = project.transform(pts.lon.to_numpy(),pts.lat.to_numpy())
    states = []
    with zipfile.ZipFile(XWALK / 'cb_2020_us_state_20m.zip') as archive:
        names = archive.namelist()
        member = lambda ext: next(n for n in names if n.endswith(ext))
        shape_crs = CRS.from_wkt(archive.read(member('.prj')).decode())
        transform = Transformer.from_crs(shape_crs, 'EPSG:5070', always_xy=True)
        reader = shapefile.Reader(shp=io.BytesIO(archive.read(member('.shp'))),
                                  shx=io.BytesIO(archive.read(member('.shx'))),
                                  dbf=io.BytesIO(archive.read(member('.dbf'))))
        for sr in reader.iterShapeRecords():
            if sr.record.as_dict()['STUSPS'] in {'AK','HI','PR'}:
                continue
            xy = np.asarray(sr.shape.points)
            xx, yy = transform.transform(xy[:,0],xy[:,1])
            points = np.column_stack([xx,yy])
            starts = list(sr.shape.parts) + [len(points)]
            vertices, codes = [], []
            for left,right in zip(starts[:-1],starts[1:]):
                ring = points[left:right]
                vertices.extend(ring)
                codes.extend([MplPath.MOVETO] + [MplPath.LINETO]*(len(ring)-2) + [MplPath.CLOSEPOLY])
            states.append(MplPath(vertices,codes))
    assert len(states) == 49  # 48 contiguous states and District of Columbia
    return pts,states


def draw_map(ax, states, points, column, colors, lower, upper, ticks, colorbar_title, percent=False):
    for path in states:
        ax.add_patch(PathPatch(path, facecolor='#f4f4f2', edgecolor=BORDER, lw=.4, zorder=0))
    values = points[column]
    assert values.between(lower,upper).all(), 'Colour scale must cover all displayed observations'
    colormap=LinearSegmentedColormap.from_list(column,colors)
    ax.scatter(points.x,points.y,c=values,cmap=colormap,norm=Normalize(lower,upper),s=7,
               linewidths=.25,edgecolors='white',zorder=3)
    ax.autoscale_view()
    ax.set_aspect('equal')
    ax.set_axis_off()
    bar_ax = ax.inset_axes([.05,-.05,.54,.035])
    bar = plt.colorbar(matplotlib.cm.ScalarMappable(norm=Normalize(lower,upper),cmap=colormap),
                       cax=bar_ax,orientation='horizontal',ticks=ticks)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0,pad=1.5,labelsize=6.5)
    bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{100*v:.0f}' if percent else f'{v:.0f}'))
    bar_ax.set_title(colorbar_title,fontsize=6.5,color=MUTED,loc='left',pad=2)


def label(ax, letter, title):
    ax.text(0,1.025,letter,transform=ax.transAxes,fontsize=8,fontweight='bold',va='bottom')
    ax.text(.06,1.025,title,transform=ax.transAxes,fontsize=7.5,va='bottom')


def main():
    plt.rcParams.update({'font.family':'Arial','font.size':7,'axes.labelsize':7,
        'xtick.labelsize':6.5,'ytick.labelsize':6.5,'text.color':INK,
        'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,
        'pdf.fonttype':42,'svg.fonttype':'none'})
    summary,month,by_zip = aggregate_exposure()
    pts,states=geographic_data()
    threshold=pd.read_csv(OUT/'zip3_thresholds.csv',dtype={'zip3':str}).set_index('zip3')
    pts=by_zip.join(pts,how='left').join(threshold[['q95']],how='left')
    assert not pts[['x','y','q95']].isna().any().any()
    visible=pts[pts.deliveries>=MIN_CELL]
    summary.update({'map_a_zip3':len(pts),'map_b_zip3':len(visible),
        'suppressed_zip3':len(pts)-len(visible),
        'suppressed_deliveries':int(pts.loc[pts.deliveries<MIN_CELL,'deliveries'].sum()),
        'threshold_min_c':float(pts.q95.min()),'threshold_max_c':float(pts.q95.max()),
        'map_b_share_min':float(visible.share_exposed.min()),
        'map_b_share_max':float(visible.share_exposed.max()),
        'followup_days':[1,60],'discharge_months':[5,6,7,8],'years':[2021,2022,2023,2024],
        'source_file':'individual_ed60.parquet',
        'source_sha256':hashlib.sha256((OUT/'individual_ed60.parquet').read_bytes()).hexdigest()})
    month.to_csv(DETAIL/'exposure_by_month_60day.csv',index=False)
    visible.reset_index()[['zip3','deliveries','exposed_deliveries','share_exposed','lat','lon']].to_csv(
        DETAIL/'map_b_source_data.csv',index=False)
    pts.reset_index()[['zip3','q95','lat','lon']].to_csv(DETAIL/'map_a_source_data.csv',index=False)
    (DETAIL/'figure_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

    fig=plt.figure(figsize=(180/25.4,116/25.4))
    grid=fig.add_gridspec(1,2,wspace=.04,left=.02,right=.98,top=.95,bottom=.42)
    ax_a,ax_b=fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1])
    ax_c=fig.add_axes([.08,.10,.88,.20])
    draw_map(ax_a,states,pts.sort_values('q95'),'q95',ORANGE,24,44,[24,29,34,39,44],
             'Extreme-heat threshold, 95th percentile Tmax (°C)')
    label(ax_a,'a','Local extreme-heat threshold')
    draw_map(ax_b,states,visible.sort_values('share_exposed'),'share_exposed',BLUE,.2,1.0,[.2,.4,.6,.8,1.0],
             'Deliveries with ≥1 extreme-heat day in 60 days (%)',True)
    label(ax_b,'b','60-day postpartum exposure, by ZIP3')
    x=np.arange(4)
    values=100*month.share_exposed.to_numpy()
    ax_c.bar(x,values,width=.56,color=BLUE[4],zorder=2)
    for xi,value in zip(x,values):
        ax_c.text(xi,value+1.5,f'{value:.0f}',ha='center',va='bottom',fontsize=7,color=MUTED)
    ax_c.set_xticks(x,['May','Jun','Jul','Aug'])
    ax_c.set_ylim(0,100)
    ax_c.set_yticks([0,25,50,75,100])
    ax_c.set_ylabel('Deliveries exposed (%)')
    ax_c.set_xlabel('Month of discharge')
    ax_c.grid(axis='y',color='#e6e5e1',linewidth=.5,zorder=0)
    for side in ['top','right','left']:ax_c.spines[side].set_visible(False)
    ax_c.spines['bottom'].set_color('#8a8984')
    ax_c.tick_params(axis='both',length=0)
    label(ax_c,'c','60-day exposure by month of discharge')
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/f'fig1_exposure_60day.{ext}',dpi=400,facecolor='white')
    plt.close(fig)

    caption = ('Fig. 1 | Spatial and seasonal variation in postpartum extreme-heat exposure across the contiguous United States. '
        'The cohort includes 1,233,044 commercially or Medicaid-insured deliveries discharged during May–August 2021–2024, '
        'with exposure measured on days 1–60 after discharge. '
        'a, Local extreme-heat thresholds for 874 three-digit ZIP code (ZIP3) areas, defined as the 95th percentile of '
        'May–September daily maximum temperature during 1988–2017. '
        'b, Percentage of deliveries followed by at least one day above the local threshold, by residential ZIP3. '
        'c, Percentage of deliveries with this exposure by month of discharge, pooled across study years; labels show rounded percentages. '
        'Map points represent housing-weighted ZIP3 centroids. Panel b excludes 12 ZIP3 areas with fewer than 11 deliveries, '
        'leaving 862 areas; panel c includes the full cohort. Temperature estimates are derived from PRISM data aggregated to ZIP3 areas.')
    (OUT/'fig1_exposure_60day_caption.txt').write_text(caption+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print(month.to_string(index=False))
    print('Created fig1_exposure_60day.png, .pdf, .svg and matching caption')


if __name__=='__main__':
    main()
