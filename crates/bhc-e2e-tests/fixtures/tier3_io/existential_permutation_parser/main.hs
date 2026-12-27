{-# LANGUAGE ExistentialQuantification #-}
module Main where
import Control.Applicative
import Data.Function ((&))
data Permutation m a = P !(Maybe a) [Branch m a]
data Branch m a = forall z. Branch (Permutation m (z -> a)) (m z)
instance Functor m => Functor (Permutation m) where
  fmap f (P v bs) = P (f <$> v) (fmap f <$> bs)
instance Functor p => Functor (Branch p) where
  fmap f (Branch perm p) = Branch (fmap (f .) perm) p
toP :: Alternative m => m a -> Permutation m a
toP = P Nothing . pure . branch
branch :: Functor m => m a -> Branch m a
branch = Branch $ pure id
foldAlt :: Alternative m => (Branch m a -> m a) -> Permutation m a -> m a
foldAlt f (P v bs) = foldr ((<|>) . f) (maybe empty pure v) bs
runP :: Alternative m => Permutation m a -> m a
runP = foldAlt f
  where f (Branch t p) = (&) <$> p <*> runP t
instance Functor m => Applicative (Permutation m) where
  pure value = P (Just value) empty
  lhs@(P f v) <*> rhs@(P g w) = P (f <*> g) $ (ins2 <$> v) <> (ins1 <$> w)
    where
      ins1 (Branch perm p) = Branch ((.) <$> lhs <*> perm) p
      ins2 (Branch perm p) = Branch (flip <$> perm <*> rhs) p
main :: IO ()
main = print (runP ((,) <$> toP (Just (1::Int)) <*> toP (Just (2::Int))))
