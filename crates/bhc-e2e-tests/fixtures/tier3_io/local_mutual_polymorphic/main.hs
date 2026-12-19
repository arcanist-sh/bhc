{-# LANGUAGE ExistentialQuantification #-}
module Main where
import Control.Applicative
import Data.Function ((&))
data Perm m a = P (Maybe a) [Branch m a]
data Branch m a = forall z. Branch (Perm m (z -> a)) (m z)
instance Functor m => Functor (Perm m) where
  fmap f (P v bs) = P (f <$> v) (fmap f <$> bs)
instance Functor p => Functor (Branch p) where
  fmap f (Branch perm p) = Branch (fmap (f .) perm) p
foldAlt :: Alternative m => (Branch m a -> m a) -> Perm m a -> m a
foldAlt f (P v bs) = foldr ((<|>) . f) (maybe empty pure v) bs
inter :: Alternative m => m b -> Perm m a -> m a
inter effect = foldAlt (runB effect)
  where
    runP :: Alternative m => m b -> Perm m a -> m a
    runP eff (P v bs) = eff *> foldr ((<|>) . runB eff) empty bs <|> maybe empty pure v
    runB :: Alternative m => m b -> Branch m a -> m a
    runB eff (Branch t p) = (&) <$> p <*> runP eff t
main :: IO ()
main = do
  let p1 = P Nothing [Branch (P (Just (+ 1)) []) (Just (41 :: Int))]
  print (inter (Just ()) p1)
  print (inter [(), ()] (P (Just 'z') [Branch (P (Just succ) []) "ab"]))
