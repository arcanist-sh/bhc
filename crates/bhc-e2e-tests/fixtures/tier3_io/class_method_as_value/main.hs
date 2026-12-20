{-# LANGUAGE MultiParamTypeClasses, FunctionalDependencies, FlexibleInstances, FlexibleContexts, UndecidableInstances #-}
module Main where
newtype AllM f b = AllM { getAllM :: f b }
class RL r s where { cnt :: r -> s -> Int; tst :: r -> s -> Bool; allM :: r -> s -> [(Int, Int)] }
class RC r s t where { match :: r -> s -> t; matchM :: MonadFail m => r -> s -> m t }
newtype Rg = Rg Char
instance RL Rg String where { cnt (Rg c) = length . filter (== c); tst (Rg c) = elem c; allM (Rg c) s = [(i, 1) | (i, d) <- zip [0 ..] s, d == c] }
failed :: MonadFail m => m b
failed = fail $ "regex failed"
nullFail :: (RC r s (AllM [] t), MonadFail m) => r -> s -> m (AllM [] t)
nullFail r s = case match r s of { AllM [] -> failed; xs -> return xs }
nullFail' :: (RC r s [t], MonadFail m) => r -> s -> m [t]
nullFail' r s = case match r s of { [] -> failed; xs -> return xs }
instance RL a b => RC a b Bool where { match = tst; matchM r s = case match r s of { False -> failed; True -> return True } }
instance RL a b => RC a b () where { match _ _ = (); matchM r s = case tst r s of { False -> failed; True -> return () } }
instance RL a b => RC a b Int where { match = cnt; matchM r s = case match r s of { 0 -> failed; x -> return x } }
instance RL a b => RC a b (AllM [] (Int, Int)) where { match r s = AllM (allM r s); matchM = nullFail }
instance RL a b => RC a b [(Int, Int)] where { match r s = getAllM (match r s); matchM = nullFail' }
main :: IO ()
main = do
  print (match (Rg 'l') "hello" :: Int, match (Rg 'z') "hello" :: Bool, match (Rg 'l') "hello" :: [(Int, Int)])
  print (matchM (Rg 'l') "hello" :: Maybe Int, matchM (Rg 'z') "hello" :: Maybe Bool, matchM (Rg 'z') "hello" :: Maybe [(Int, Int)])
  b <- matchM (Rg 'h') "hello"
  print (b :: Bool)
  print (fmap getAllM (matchM (Rg 'l') "hello" :: Maybe (AllM [] (Int, Int))))
