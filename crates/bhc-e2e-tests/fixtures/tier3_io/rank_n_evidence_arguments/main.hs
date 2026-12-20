module Main where
import qualified Data.Map as M
import Data.Functor.Identity
import Data.List.NonEmpty (NonEmpty (..))
import Data.Functor.Compose
import Data.Functor.Const
m :: Functor f => f Int -> f String
m t = fmap show t
k :: Functor f => f Int -> f Char
k t = 'x' <$ t
asL :: (a -> Bool) -> (forall t. Foldable t => t a -> Bool)
asL p = any p
inner :: Foldable t => t Int -> Int
inner t = go 3 where { go 0 = 0; go n = sum t + go (n - 1 :: Int) }
main :: IO ()
main = print (asL even [1, 2 :: Int], asL (> 3) (Just (2 :: Int)), 0)
