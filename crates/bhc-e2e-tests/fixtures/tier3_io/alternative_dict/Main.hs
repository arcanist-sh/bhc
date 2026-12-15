-- Alternative at a type variable (spec/BHC-BRIEF-0011 step 3): an instance
-- with an Alternative context (a library MyAlt, Data.Monoid's Alt) at Maybe,
-- lists and a user parser, and Alternative f => functions.
import Control.Applicative
import Data.Monoid
import Lib

newtype P a = P { runP :: String -> Maybe (a, String) }

instance Functor P where
  fmap f (P p) = P (\s -> case p s of
    Nothing -> Nothing
    Just (a, r) -> Just (f a, r))

instance Applicative P where
  pure x = P (\s -> Just (x, s))
  P pf <*> P pa = P (\s -> case pf s of
    Nothing -> Nothing
    Just (f, r) -> case pa r of
      Nothing -> Nothing
      Just (a, r') -> Just (f a, r'))

instance Alternative P where
  empty = P (const Nothing)
  P a <|> P b = P (\s -> case a s of
    Nothing -> b s
    r -> r)

char :: Char -> P Char
char c = P (\s -> case s of
  (x : xs) | x == c -> Just (c, xs)
  _ -> Nothing)

main :: IO ()
firstOf :: Alternative f => [f a] -> f a
firstOf = foldr (<|>) empty

main :: IO ()
main = do
  print (getAlt (Alt Nothing <> Alt (Just (5 :: Int))))
  print (getAlt (Alt [1 :: Int] <> Alt [2]))
  print (getAlt (mconcat [Alt Nothing, Alt (Just 'a'), Alt (Just 'b')]))
  print (getAlt (mempty :: Alt [] Int))
  print (runP (getAlt (foldMap (Alt . char) "xyz")) "zap")
  print (runP (getAlt (Alt (char 'q') <> mempty)) "abc")
  print (getMyAlt (MyAlt Nothing <> MyAlt (Just 'm')))
  print (getMyAlt (mconcat [MyAlt [1 :: Int], MyAlt [], MyAlt [2, 3]]))
  print (runP (getMyAlt (MyAlt (char 'a') <> MyAlt (char 'b'))) "bc")
  print (firstOf [Nothing, Just True], runP (firstOf [char 'x', char 'y']) "yz")
