{-# LANGUAGE RankNTypes #-}
module Main where
import A
m2l :: Maybe a -> [a]
m2l m = case m of { Just x -> [x]; Nothing -> [] }
main :: IO ()
main = do
  print (runNT (NT m2l) (Just 'c'))
  print (runDT (DT m2l) (Just 'c'))
  let n = NT m2l
      d = DT m2l
  print (runNT n (Just 'c'), runNT n (Just 2.5), runNT n (Just True))
  print (runDT d (Just 'c'), runDT d (Just 2.5), runDT d (Just True))
