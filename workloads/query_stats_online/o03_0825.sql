SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND c.Score=4 AND ph.CreationDate>='2011-01-06 13:39:09'::timestamp AND ph.PostHistoryTypeId=10;
