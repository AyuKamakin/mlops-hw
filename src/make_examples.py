import os
from dotenv import load_dotenv
from train import load_data, split_data, build_pipeline, num_cols, cat_cols

load_dotenv()
df=load_data()
train, test=split_data(df)

pipe=build_pipeline()
pipe.fit(train[num_cols+cat_cols], train['price'])

#предсказания только для теста, чтобы модель эти объявления не видела при обучении
test=test.copy()
test['prediction']=pipe.predict(test[num_cols+cat_cols])

os.makedirs('examples', exist_ok=True)
base=test[test['snapshot_date']=='2026-03-21']
new=test[test["snapshot_date"]=='2026-09-17']
base.to_csv('examples/base.csv', index=False)
new.to_csv('examples/new.csv', index=False)
print('base', base.shape, 'new', new.shape)
