-- |
-- Module      : Data.Text.Lazy.More
-- Description : The functions of Data.Text.Lazy the builtin table lacks
-- License     : BSD-3-Clause
--
-- Written over the builtin operations. An import of "Data.Text.Lazy" that uses
-- one of these names brings this module in.
module Data.Text.Lazy.More
  ( all, any, break, breakOn, breakOnAll, breakOnEnd, center, chunksOf
  , commonPrefixes, concat, concatMap, cons, count, dropAround, dropEnd
  , dropWhile, dropWhileEnd, elem, filter, find, foldl, foldl', foldr, group
  , groupBy, index, init, inits, intercalate, intersperse, isInfixOf
  , isPrefixOf, isSuffixOf, justifyLeft, justifyRight, last, lines, map
  , mapAccumL, maximum, minimum, partition, replace, replicate, reverse, scanl
  , singleton, snoc, span, split, splitAt, splitOn, strip, stripEnd
  , stripPrefix, stripStart, stripSuffix, tails, takeEnd, takeWhile
  , takeWhileEnd, toCaseFold, toLower, toTitle, toUpper, transpose, unfoldr
  , unlines, unsnoc, unwords, words, zip, zipWith, uncons, compareLength
  , foldl1, foldl1', foldr1, scanl1, scanr, scanr1, mapAccumR, unfoldrN
  ) where

import Prelude hiding
  ( all, any, break, concat, concatMap, dropWhile, elem, filter, foldl, foldr
  , init, last, lines, map, maximum, minimum, replicate, reverse, scanl, span
  , splitAt, takeWhile, unlines, unwords, words, zip, zipWith, foldl1, foldr1
  , scanl1, scanr, scanr1
  )
import Data.Int (Int64)
import qualified Data.List
import qualified Data.Text as T
import Data.Text.Lazy (Text, fromStrict, toStrict)
import qualified Data.Text.Lazy as L
import qualified Prelude

all :: (Char -> Bool) -> Text -> Bool
all a b = T.all a (toStrict b)

any :: (Char -> Bool) -> Text -> Bool
any a b = T.any a (toStrict b)

break :: (Char -> Bool) -> Text -> (Text, Text)
break a b = both (T.break a (toStrict b))

breakOn :: Text -> Text -> (Text, Text)
breakOn a b = both (T.breakOn (toStrict a) (toStrict b))

breakOnAll :: Text -> Text -> [(Text, Text)]
breakOnAll a b = Prelude.map both (T.breakOnAll (toStrict a) (toStrict b))

breakOnEnd :: Text -> Text -> (Text, Text)
breakOnEnd a b = both (T.breakOnEnd (toStrict a) (toStrict b))

center :: Int64 -> Char -> Text -> Text
center a b c = fromStrict (T.center (fromIntegral a) b (toStrict c))

chunksOf :: Int64 -> Text -> [Text]
chunksOf a b = Prelude.map fromStrict (T.chunksOf (fromIntegral a) (toStrict b))

commonPrefixes :: Text -> Text -> Maybe (Text, Text, Text)
commonPrefixes a b =
  fmap
    (\(x, y, z) -> (fromStrict x, fromStrict y, fromStrict z))
    (T.commonPrefixes (toStrict a) (toStrict b))

concat :: [Text] -> Text
concat a = fromStrict (T.concat (Prelude.map toStrict a))

concatMap :: (Char -> Text) -> Text -> Text
concatMap a b = fromStrict (T.concatMap (toStrict . a) (toStrict b))

cons :: Char -> Text -> Text
cons a b = fromStrict (T.cons a (toStrict b))

count :: Text -> Text -> Int64
count a b = fromIntegral (T.count (toStrict a) (toStrict b))

dropAround :: (Char -> Bool) -> Text -> Text
dropAround a b = fromStrict (T.dropAround a (toStrict b))

dropEnd :: Int64 -> Text -> Text
dropEnd a b = fromStrict (T.dropEnd (fromIntegral a) (toStrict b))

dropWhile :: (Char -> Bool) -> Text -> Text
dropWhile a b = fromStrict (T.dropWhile a (toStrict b))

dropWhileEnd :: (Char -> Bool) -> Text -> Text
dropWhileEnd a b = fromStrict (T.dropWhileEnd a (toStrict b))

elem :: Char -> Text -> Bool
elem a b = T.elem a (toStrict b)

filter :: (Char -> Bool) -> Text -> Text
filter a b = fromStrict (T.filter a (toStrict b))

find :: (Char -> Bool) -> Text -> Maybe Char
find a b = T.find a (toStrict b)

foldl :: (a -> Char -> a) -> a -> Text -> a
foldl a b c = T.foldl a b (toStrict c)

foldl' :: (a -> Char -> a) -> a -> Text -> a
foldl' a b c = T.foldl' a b (toStrict c)

foldr :: (Char -> a -> a) -> a -> Text -> a
foldr a b c = T.foldr a b (toStrict c)

group :: Text -> [Text]
group a = Prelude.map fromStrict (T.group (toStrict a))

groupBy :: (Char -> Char -> Bool) -> Text -> [Text]
groupBy a b = Prelude.map fromStrict (T.groupBy a (toStrict b))

index :: Text -> Int64 -> Char
index a b = T.index (toStrict a) (fromIntegral b)

init :: Text -> Text
init a = fromStrict (T.init (toStrict a))

inits :: Text -> [Text]
inits a = Prelude.map fromStrict (T.inits (toStrict a))

intercalate :: Text -> [Text] -> Text
intercalate a b = fromStrict (T.intercalate (toStrict a) (Prelude.map toStrict b))

intersperse :: Char -> Text -> Text
intersperse a b = fromStrict (T.intersperse a (toStrict b))

isInfixOf :: Text -> Text -> Bool
isInfixOf a b = T.isInfixOf (toStrict a) (toStrict b)

isPrefixOf :: Text -> Text -> Bool
isPrefixOf a b = T.isPrefixOf (toStrict a) (toStrict b)

isSuffixOf :: Text -> Text -> Bool
isSuffixOf a b = T.isSuffixOf (toStrict a) (toStrict b)

justifyLeft :: Int64 -> Char -> Text -> Text
justifyLeft a b c = fromStrict (T.justifyLeft (fromIntegral a) b (toStrict c))

justifyRight :: Int64 -> Char -> Text -> Text
justifyRight a b c = fromStrict (T.justifyRight (fromIntegral a) b (toStrict c))

last :: Text -> Char
last a = T.last (toStrict a)

lines :: Text -> [Text]
lines a = Prelude.map fromStrict (T.lines (toStrict a))

map :: (Char -> Char) -> Text -> Text
map a b = fromStrict (T.map a (toStrict b))

mapAccumL :: (a -> Char -> (a, Char)) -> a -> Text -> (a, Text)
mapAccumL a b c = fmap fromStrict (T.mapAccumL a b (toStrict c))

maximum :: Text -> Char
maximum a = T.maximum (toStrict a)

minimum :: Text -> Char
minimum a = T.minimum (toStrict a)

partition :: (Char -> Bool) -> Text -> (Text, Text)
partition a b = both (T.partition a (toStrict b))

replace :: Text -> Text -> Text -> Text
replace a b c = fromStrict (T.replace (toStrict a) (toStrict b) (toStrict c))

replicate :: Int64 -> Text -> Text
replicate a b = fromStrict (T.replicate (fromIntegral a) (toStrict b))

reverse :: Text -> Text
reverse a = fromStrict (T.reverse (toStrict a))

scanl :: (Char -> Char -> Char) -> Char -> Text -> Text
scanl a b c = fromStrict (T.scanl a b (toStrict c))

singleton :: Char -> Text
singleton a = fromStrict (T.singleton a)

snoc :: Text -> Char -> Text
snoc a b = fromStrict (T.snoc (toStrict a) b)

span :: (Char -> Bool) -> Text -> (Text, Text)
span a b = both (T.span a (toStrict b))

split :: (Char -> Bool) -> Text -> [Text]
split a b = Prelude.map fromStrict (T.split a (toStrict b))

splitAt :: Int64 -> Text -> (Text, Text)
splitAt a b = both (T.splitAt (fromIntegral a) (toStrict b))

splitOn :: Text -> Text -> [Text]
splitOn a b = Prelude.map fromStrict (T.splitOn (toStrict a) (toStrict b))

strip :: Text -> Text
strip a = fromStrict (T.strip (toStrict a))

stripEnd :: Text -> Text
stripEnd a = fromStrict (T.stripEnd (toStrict a))

stripPrefix :: Text -> Text -> Maybe Text
stripPrefix a b = fmap fromStrict (T.stripPrefix (toStrict a) (toStrict b))

stripStart :: Text -> Text
stripStart a = fromStrict (T.stripStart (toStrict a))

stripSuffix :: Text -> Text -> Maybe Text
stripSuffix a b = fmap fromStrict (T.stripSuffix (toStrict a) (toStrict b))

tails :: Text -> [Text]
tails a = Prelude.map fromStrict (T.tails (toStrict a))

takeEnd :: Int64 -> Text -> Text
takeEnd a b = fromStrict (T.takeEnd (fromIntegral a) (toStrict b))

takeWhile :: (Char -> Bool) -> Text -> Text
takeWhile a b = fromStrict (T.takeWhile a (toStrict b))

takeWhileEnd :: (Char -> Bool) -> Text -> Text
takeWhileEnd a b = fromStrict (T.takeWhileEnd a (toStrict b))

toCaseFold :: Text -> Text
toCaseFold a = fromStrict (T.toCaseFold (toStrict a))

toLower :: Text -> Text
toLower a = fromStrict (T.toLower (toStrict a))

toTitle :: Text -> Text
toTitle a = fromStrict (T.toTitle (toStrict a))

toUpper :: Text -> Text
toUpper a = fromStrict (T.toUpper (toStrict a))

transpose :: [Text] -> [Text]
transpose a = Prelude.map fromStrict (T.transpose (Prelude.map toStrict a))

unfoldr :: (a -> Maybe (Char, a)) -> a -> Text
unfoldr a b = fromStrict (T.unfoldr a b)

unlines :: [Text] -> Text
unlines a = fromStrict (T.unlines (Prelude.map toStrict a))

unsnoc :: Text -> Maybe (Text, Char)
unsnoc a = fmap (\(s, x) -> (fromStrict s, x)) (T.unsnoc (toStrict a))

unwords :: [Text] -> Text
unwords a = fromStrict (T.unwords (Prelude.map toStrict a))

words :: Text -> [Text]
words a = Prelude.map fromStrict (T.words (toStrict a))

zip :: Text -> Text -> [(Char, Char)]
zip a b = T.zip (toStrict a) (toStrict b)

zipWith :: (Char -> Char -> Char) -> Text -> Text -> Text
zipWith a b c = fromStrict (T.zipWith a (toStrict b) (toStrict c))

uncons :: Text -> Maybe (Char, Text)
uncons t
  | L.null t = Nothing
  | otherwise = Just (L.head t, L.tail t)

compareLength :: Text -> Int64 -> Ordering
compareLength t n = compare (L.length t) n

foldl1 :: (Char -> Char -> Char) -> Text -> Char
foldl1 f t = foldl f (L.head t) (L.tail t)

foldl1' :: (Char -> Char -> Char) -> Text -> Char
foldl1' f t = foldl' f (L.head t) (L.tail t)

foldr1 :: (Char -> Char -> Char) -> Text -> Char
foldr1 f t = foldr f (last t) (init t)

scanl1 :: (Char -> Char -> Char) -> Text -> Text
scanl1 f t = L.pack (Prelude.scanl1 f (L.unpack t))

scanr :: (Char -> Char -> Char) -> Char -> Text -> Text
scanr f z t = L.pack (Prelude.scanr f z (L.unpack t))

scanr1 :: (Char -> Char -> Char) -> Text -> Text
scanr1 f t = L.pack (Prelude.scanr1 f (L.unpack t))

mapAccumR :: (a -> Char -> (a, Char)) -> a -> Text -> (a, Text)
mapAccumR f z t = fmap L.pack (Data.List.mapAccumR f z (L.unpack t))

unfoldrN :: Int64 -> (a -> Maybe (Char, a)) -> a -> Text
unfoldrN n f z = L.pack (Prelude.take (fromIntegral n) (Data.List.unfoldr f z))

both :: (T.Text, T.Text) -> (Text, Text)
both (a, b) = (fromStrict a, fromStrict b)
