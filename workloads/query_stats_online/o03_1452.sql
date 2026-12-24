SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND c.Score=6 AND ph.CreationDate>='2014-07-26 14:37:20'::timestamp AND ph.PostHistoryTypeId=1;
